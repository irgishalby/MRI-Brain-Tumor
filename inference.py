"""Model loading, preprocessing, prediction and Grad-CAM.

If a model file is missing (models still training) that model runs in demo mode:
a mock predictor returns plausible probabilities and a fake heatmap.
"""
import hashlib
import io
import json
import logging
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

log = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent / "models"
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
IMG_SIZE = 224
HEATMAP_ALPHA = 0.4

_info_file = MODEL_DIR / "model_info.json"
if _info_file.exists():
    _info = json.loads(_info_file.read_text(encoding="utf-8"))
    CLASS_NAMES = _info.get("class_names", CLASS_NAMES)
    _size = _info.get("img_size", IMG_SIZE)
    IMG_SIZE = int(_size[0] if isinstance(_size, (list, tuple)) else _size)

TUMOR_CLASSES = set(CLASS_NAMES) - {"notumor"}

MODELS = {
    "densenet": {"name": "DenseNet121", "file": "densenet121_finetuned.keras", "layer": "conv5_block16_2_conv"},
    "cnn": {"name": "CNN Baseline", "file": "cnn_baseline.keras", "layer": None},  # None = last Conv2D
}

_status = {key: "loading" for key in MODELS}  # loading | ready | demo
_models = {}  # key -> compiled forward function (graph mode)
_gradcam = {}
_lock = threading.Lock()


# ---------- public API ----------

def start_loading() -> None:
    """Mark missing models as demo, then load the rest once in a background thread."""
    for key, spec in MODELS.items():
        if not (MODEL_DIR / spec["file"]).exists():
            _status[key] = "demo"
    if any(s == "loading" for s in _status.values()):
        threading.Thread(target=_load_all, daemon=True).start()


def status(key: str) -> str:
    return _status[key]


def load_image(data: bytes) -> Image.Image:
    """Decode untrusted upload bytes; raises ValueError if not a readable JPG/PNG."""
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in {"JPEG", "PNG"}:
            raise ValueError(f"unsupported format {img.format}")
        img.load()
    except Exception as e:  # PIL raises many types for corrupt files
        raise ValueError("Not a valid JPG or PNG image") from e
    return img


def preprocess(image: Image.Image) -> Image.Image:
    """Fix EXIF rotation, force 3-channel RGB (grayscale MRIs), resize. Pixels stay 0-255."""
    return ImageOps.exif_transpose(image).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)


def predict(image: Image.Image, key: str) -> dict:
    """-> {probs, label, confidence, inference_ms, image, heatmap, demo}. Blocking: call via run.io_bound."""
    img = preprocess(image)
    x = np.asarray(img, dtype=np.float32)[None]  # normalization lives inside the models: no /255
    model = _models.get(key)
    if model is None:
        return _mock(img, x, key)
    with _lock:
        t0 = time.perf_counter()
        probs = np.asarray(model(x))[0]
        ms = (time.perf_counter() - t0) * 1000
        cam = None
        if key in _gradcam:
            try:
                cam = _gradcam[key](x, int(probs.argmax()))
            except Exception:
                log.exception("Grad-CAM failed for %s", key)
    return _result(img, probs, ms, cam, demo=False)


# ---------- internals ----------

def _result(img, probs, ms, cam, demo):
    idx = int(np.argmax(probs))
    return {
        "probs": {c: float(p) for c, p in zip(CLASS_NAMES, probs)},
        "label": CLASS_NAMES[idx],
        "confidence": float(probs[idx]),
        "inference_ms": float(ms),
        "image": img,
        "heatmap": overlay(img, cam) if cam is not None else None,
        "cam": cam,
        "demo": demo,
    }


def _mock(img, x, key):
    seed = hashlib.sha256(x.tobytes() + key.encode()).digest()[:8]  # same image+model -> same result
    rng = np.random.default_rng(int.from_bytes(seed, "little"))
    alpha = np.ones(len(CLASS_NAMES))
    alpha[rng.integers(len(CLASS_NAMES))] = rng.uniform(4, 25)  # sometimes confident, sometimes not
    probs = rng.dirichlet(alpha)
    yy, xx = np.mgrid[0:14, 0:14]
    cy, cx = rng.uniform(4, 10, 2)
    cam = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 8.0)
    return _result(img, probs, rng.uniform(12, 25), cam, demo=True)


def display_pair(image: Image.Image, cam, size: int = 512):
    """Sharper copies for the viewer: same square resize the model saw, at `size` px; overlay is None without a CAM."""
    big = ImageOps.exif_transpose(image).convert("RGB").resize((size, size), Image.LANCZOS)
    return big, (overlay(big, cam) if cam is not None else None)


def jet(v: np.ndarray) -> np.ndarray:
    """Matplotlib-style jet colormap for values in [0, 1] -> uint8 RGB."""
    rgb = [np.clip(1.5 - np.abs(4 * v - k), 0, 1) for k in (3, 2, 1)]
    return (np.stack(rgb, axis=-1) * 255).astype(np.uint8)


def overlay(img: Image.Image, cam: np.ndarray) -> Image.Image:
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-8)
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    heat = Image.fromarray(jet(np.asarray(cam_img) / 255.0))
    return Image.blend(img, heat, HEATMAP_ALPHA)


def _load_all():
    import tensorflow as tf  # imported lazily: slow, and not needed in demo mode
    from tensorflow.keras.applications.densenet import preprocess_input

    for key, spec in MODELS.items():
        if _status[key] != "loading":
            continue
        try:
            model = tf.keras.models.load_model(
                MODEL_DIR / spec["file"], safe_mode=False,
                custom_objects={"preprocess_input": preprocess_input, "tf": tf},  # globals for the Lambda layer
            )
            # graph mode: eager DenseNet121 is ~10x slower per image on CPU
            infer = tf.function(lambda x, m=model: m(x, training=False))
            zeros = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), np.float32)
            infer(zeros)  # warm-up: trace once at startup, not on the first visitor
            _models[key] = infer
            try:
                cam_fn = _build_gradcam(tf, model, spec["layer"] or _last_conv_name(tf, model))
                cam_fn(zeros, 0)
                _gradcam[key] = cam_fn
            except Exception:
                log.exception("Grad-CAM unavailable for %s", key)
            _status[key] = "ready"
            log.info("Loaded %s", spec["name"])
        except Exception:
            log.exception("Could not load %s, using demo mode", spec["name"])
            _status[key] = "demo"


def _sublayers(model):
    """Yield (container, layer) for every layer, descending into nested models."""
    for layer in model.layers:
        yield model, layer
        if hasattr(layer, "layers"):
            yield from _sublayers(layer)


def _last_conv_name(tf, model):
    convs = [l.name for _, l in _sublayers(model) if isinstance(l, tf.keras.layers.Conv2D)]
    if not convs:
        raise ValueError("no Conv2D layer found")
    return convs[-1]


def _build_gradcam(tf, model, layer_name):
    container, conv = next((c, l) for c, l in _sublayers(model) if l.name == layer_name)

    if container is model:
        grad_model = tf.keras.Model(model.inputs, [conv.output, model.output])
        forward = lambda x: grad_model(x, training=False)  # noqa: E731
    else:
        # Conv layer lives inside a nested base model (e.g. DenseNet121 inside the classifier).
        # shortcut: assumes the outer model is a linear chain (standard transfer-learning head); rebuild the graph if not.
        inner = tf.keras.Model(container.inputs, [conv.output, container.output])

        def forward(x):
            conv_out = None
            for layer in model.layers:
                if isinstance(layer, tf.keras.layers.InputLayer):
                    continue
                if layer is container:
                    conv_out, x = inner(x, training=False)
                else:
                    x = layer(x, training=False)
            return conv_out, x

    @tf.function
    def compute(x, class_idx):
        with tf.GradientTape() as tape:
            conv_out, preds = forward(x)
            score = tf.gather(preds, class_idx, axis=1)
        grads = tape.gradient(score, conv_out)
        weights = tf.reduce_mean(grads, axis=(1, 2))
        return tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]

    # class index as a tensor so all four classes share one traced graph
    return lambda x, class_idx: compute(tf.convert_to_tensor(x), tf.constant(class_idx)).numpy()


if __name__ == "__main__":  # self-check (demo path, no TensorFlow needed)
    assert jet(np.array(0.0)).tolist() == [0, 0, 127] and jet(np.array(1.0)).tolist() == [127, 0, 0]
    gray = Image.fromarray((np.random.default_rng(0).random((300, 260)) * 255).astype(np.uint8), "L")
    r = predict(gray, "densenet")  # start_loading() not called here -> mock path
    assert r["demo"] and set(r["probs"]) == set(CLASS_NAMES)
    assert abs(sum(r["probs"].values()) - 1) < 1e-6 and r["label"] == max(r["probs"], key=r["probs"].get)
    assert r["image"].mode == "RGB" and r["image"].size == r["heatmap"].size == (IMG_SIZE, IMG_SIZE)
    big, ov = display_pair(gray, r["cam"], 300)
    assert big.size == ov.size == (300, 300) and display_pair(gray, None)[1] is None
    assert predict(gray, "cnn")["probs"] == predict(gray, "cnn")["probs"], "mock must be deterministic"
    assert predict(gray, "cnn")["probs"] != r["probs"], "models should disagree in demo mode"
    buf = io.BytesIO()
    gray.save(buf, "PNG")
    assert load_image(buf.getvalue()).size == (260, 300)
    try:
        load_image(b"not an image")
        raise AssertionError("bad bytes accepted")
    except ValueError:
        pass
    print("inference self-check OK")
