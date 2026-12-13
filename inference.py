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

import cv2
import numpy as np
from PIL import Image, ImageOps

import config
from preprocessing import preprocess_np

log = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent / "models"
CLASS_NAMES = config.CLASS_NAMES
IMG_SIZE = config.IMG_SIZE

_info_file = MODEL_DIR / "model_info.json"
if _info_file.exists():  # the exported model is the source of truth for class order
    CLASS_NAMES = json.loads(_info_file.read_text(encoding="utf-8")).get("class_names", CLASS_NAMES)

TUMOR_CLASSES = [c for c in CLASS_NAMES if c != config.NO_TUMOR]

MODELS = {
    "densenet": {"name": "DenseNet121", "file": "densenet121_finetuned.keras"},
    "cnn": {"name": "CNN Baseline", "file": "cnn_baseline.keras"},
}

_status = {key: "loading" for key in MODELS}  # loading | ready | demo
_models = {}  # key -> compiled forward function (graph mode)
_gradcam = {}  # (model key, configured layer) -> cam function
_cam_shapes = {}  # (model key, resolved layer) -> feature-map shape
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
    """Decode untrusted image bytes; raises ValueError if not a readable JPG/PNG/WebP."""
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in {"JPEG", "PNG", "WEBP"}:
            raise ValueError(f"unsupported format {img.format}")
        img.load()
    except Exception as e:  # PIL raises many types for corrupt files
        raise ValueError("Not a valid JPG, PNG or WebP image") from e
    return img


def preprocess(image: Image.Image) -> np.ndarray:
    """Fix EXIF rotation, force RGB, then the training preprocessing. -> (IMG_SIZE, IMG_SIZE, 3) float32 0-255."""
    return preprocess_np(np.asarray(ImageOps.exif_transpose(image).convert("RGB")))


def predict(image: Image.Image, key: str, pre: np.ndarray | None = None, detail: bool = False) -> dict:
    """-> {probs, label, confidence, inference_ms, preprocessed, heatmap_overlay, attention, gradcam_layer, demo}.

    Blocking: call via run.io_bound. `preprocessed` and `heatmap_overlay` are PIL images of the same
    224x224 frame, so the heatmap lines up. `attention` = share of Grad-CAM heat inside the brain (0-1).
    `detail` uses the sharper Grad-CAM layer (config.GRADCAM_DETAIL_LAYERS) where the model has one.
    Pass `pre` (from preprocess) to skip preprocessing again when running both models on one image.
    """
    pre = preprocess(image) if pre is None else pre
    layer = gradcam_layer(key, detail)
    model = _models.get(key)
    if model is None:
        return _mock(pre, key, layer)
    x = pre[None]  # normalization lives inside the models: no /255
    with _lock:
        t0 = time.perf_counter()
        cam = None
        try:
            probs, cam = _gradcam[key, layer](x)  # one forward + backward pass gives both
        except Exception:
            if (key, layer) in _gradcam:
                log.exception("Grad-CAM failed for %s / %s", key, layer)
            probs = np.asarray(model(x))[0]
        ms = (time.perf_counter() - t0) * 1000
    return _result(pre, probs, ms, cam, layer, demo=False)


def gradcam_layer(key: str, detail: bool = False) -> str | None:
    """Configured Grad-CAM layer name; None = last Conv2D (resolved at load time)."""
    if detail and config.GRADCAM_DETAIL_LAYERS.get(key):
        return config.GRADCAM_DETAIL_LAYERS[key]
    return config.GRADCAM_LAYERS.get(key)


def gradcam_shapes() -> dict:
    """(model key, layer) -> feature-map shape, for the loaded models."""
    return dict(_cam_shapes)


def overlay(pre: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Jet heatmap of `cam` (0-1) blended over the preprocessed image, as in the notebook. -> uint8 RGB."""
    base = np.clip(pre, 0, 255).astype(np.uint8)
    hm = cv2.resize(np.asarray(cam, np.float32), base.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    hm = np.uint8(255 * np.clip(hm, 0, 1))
    color = cv2.cvtColor(cv2.applyColorMap(hm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(color, config.HEATMAP_ALPHA, base, 1 - config.HEATMAP_ALPHA, 0)


def brain_interior_mask(pre: np.ndarray) -> np.ndarray:
    """Head area (pixel > 0, holes filled) eroded by config.BRAIN_ERODE_PX so skull and scalp don't count.
    Filling first matters: dark areas inside the head (ventricles on FLAIR) are 0 and eroding them ate the brain around them."""
    raw = (pre[..., 0] > 0).astype(np.uint8)
    contours, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    head = cv2.drawContours(np.zeros_like(raw), contours, -1, 1, cv2.FILLED)
    k = np.ones((2 * config.BRAIN_ERODE_PX + 1,) * 2, np.uint8)
    return cv2.erode(head, k) > 0


def attention_inside_brain(pre: np.ndarray, cam: np.ndarray) -> float:
    """Share of Grad-CAM heat inside the brain interior (notebook: heat_inside_brain)."""
    hm = cv2.resize(np.asarray(cam, np.float32), pre.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    hm = np.clip(hm, 0, None)
    return float(hm[brain_interior_mask(pre)].sum() / (hm.sum() + 1e-8))


# ---------- internals ----------

def _result(pre, probs, ms, cam, layer, demo):
    idx = int(np.argmax(probs))
    return {
        "probs": {c: float(p) for c, p in zip(CLASS_NAMES, probs)},
        "label": CLASS_NAMES[idx],
        "confidence": float(probs[idx]),
        "inference_ms": float(ms),
        "preprocessed": Image.fromarray(np.clip(pre, 0, 255).astype(np.uint8)),
        "heatmap_overlay": Image.fromarray(overlay(pre, cam)) if cam is not None else None,
        "attention": attention_inside_brain(pre, cam) if cam is not None else None,
        "gradcam_layer": layer,
        "demo": demo,
    }


def _mock(pre, key, layer):
    seed = hashlib.sha256(pre.tobytes() + f"{key}/{layer}".encode()).digest()[:8]  # same input -> same result
    rng = np.random.default_rng(int.from_bytes(seed, "little"))
    alpha = np.ones(len(CLASS_NAMES))
    alpha[rng.integers(len(CLASS_NAMES))] = rng.uniform(4, 25)  # sometimes confident, sometimes not
    probs = rng.dirichlet(alpha)
    # fake hot spot centred on a random head pixel; lands near the skull sometimes, like a real model
    ys, xs = np.nonzero(pre[..., 0] > 0)
    i = rng.integers(len(ys)) if len(ys) else None
    cy, cx = (ys[i] * 14 / IMG_SIZE, xs[i] * 14 / IMG_SIZE) if i is not None else (7, 7)
    yy, xx = np.mgrid[0:14, 0:14]
    cam = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 6.0)
    return _result(pre, probs, rng.uniform(12, 25), cam, layer, demo=True)


def _load_all():
    import tensorflow as tf  # imported lazily: slow, and not needed in demo mode
    from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess

    for key, spec in MODELS.items():
        if _status[key] != "loading":
            continue
        try:
            # The DenseNet Lambda layer stores its function by name only: pass the function, allow Lambda loading.
            model = tf.keras.models.load_model(
                MODEL_DIR / spec["file"], safe_mode=key != "densenet",
                custom_objects={"preprocess_input": densenet_preprocess},
            )
            # graph mode: eager DenseNet121 is ~10x slower per image on CPU
            infer = tf.function(lambda x, m=model: m(x, training=False))
            zeros = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), np.float32)
            infer(zeros)  # warm-up: trace once at startup, not on the first visitor
            _models[key] = infer
            for detail in (False, True):
                layer = gradcam_layer(key, detail)
                if (key, layer) in _gradcam:
                    continue  # no separate detail layer for this model
                try:
                    cam_fn, shape = _build_gradcam(tf, model, layer or _last_conv_name(tf, model))
                    cam_fn(zeros)
                    _gradcam[key, layer] = cam_fn
                    _cam_shapes[key, layer or _last_conv_name(tf, model)] = shape
                except Exception:
                    log.exception("Grad-CAM unavailable for %s / %s", key, layer)
            _status[key] = "ready"
            log.info("Loaded %s", spec["name"])
        except Exception:
            log.exception("Could not load %s, using demo mode", spec["name"])
            _status[key] = "demo"


def _last_conv_name(tf, model):
    return next(l.name for l in reversed(model.layers) if isinstance(l, tf.keras.layers.Conv2D))


def _build_gradcam(tf, model, layer_name):
    """Notebook make_gradcam_heatmap for the predicted class. Returns fn(x) -> (probs, cam 0-1), and the map shape.

    d(predicted class score)/d(feature map) -> spatial mean -> weighted sum -> ReLU -> /max.
    """
    layer = model.get_layer(layer_name)
    grad_model = tf.keras.Model(model.inputs, [layer.output, model.output])

    @tf.function
    def compute(x):
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(x, training=False)
            score = tf.reduce_max(preds, axis=1)  # = score of the predicted (argmax) class
        grads = tape.gradient(score, conv_out)
        weights = tf.reduce_mean(grads, axis=(0, 1, 2))
        cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1))
        return preds[0], cam / (tf.reduce_max(cam) + 1e-8)

    def fn(x):
        probs, cam = compute(tf.convert_to_tensor(x))
        return probs.numpy(), cam.numpy()

    return fn, tuple(layer.output.shape[1:])


if __name__ == "__main__":  # self-check (demo path, no TensorFlow needed)
    rng = np.random.default_rng(0)
    head = np.zeros((300, 260), np.uint8)
    cv2.ellipse(head, (130, 150), (100, 120), 0, 0, 360, 120, -1)  # fake brain on black background
    head = np.clip(head + rng.normal(0, 20, head.shape) * (head > 0), 0, 255).astype(np.uint8)
    gray = Image.fromarray(head, "L")
    r = predict(gray, "densenet")  # start_loading() not called here -> mock path
    assert r["demo"] and set(r["probs"]) == set(CLASS_NAMES)
    assert abs(sum(r["probs"].values()) - 1) < 1e-6 and r["label"] == max(r["probs"], key=r["probs"].get)
    assert r["preprocessed"].mode == "RGB" and r["preprocessed"].size == r["heatmap_overlay"].size == (IMG_SIZE, IMG_SIZE)
    assert predict(gray, "cnn")["probs"] == predict(gray, "cnn")["probs"], "mock must be deterministic"
    assert predict(gray, "cnn")["probs"] != r["probs"], "models should disagree in demo mode"
    assert 0 <= r["attention"] <= 1 and r["gradcam_layer"] == config.GRADCAM_LAYERS["densenet"]
    assert predict(gray, "densenet", detail=True)["gradcam_layer"] == config.GRADCAM_DETAIL_LAYERS["densenet"]
    pre = preprocess(gray)
    inside = brain_interior_mask(pre).astype(np.float32)
    assert attention_inside_brain(pre, inside) > 0.95, "heat only inside the brain -> ~1"
    assert attention_inside_brain(pre, 1 - inside) < 0.2, "heat only outside -> ~0"
    jet = overlay(np.zeros((4, 4, 3), np.float32), np.array([[0.0, 1.0]]))
    assert jet[0, 0, 2] > jet[0, 0, 0] and jet[0, -1, 0] > jet[0, -1, 2], "low=blue, high=red"
    buf = io.BytesIO()
    gray.save(buf, "PNG")
    assert load_image(buf.getvalue()).size == (260, 300)
    try:
        load_image(b"not an image")
        raise AssertionError("bad bytes accepted")
    except ValueError:
        pass
    print("inference self-check OK")
