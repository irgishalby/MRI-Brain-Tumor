"""Export the Keras models for the static (in-browser) site.

Writes web/models/<key>.onnx with two outputs: the Grad-CAM feature map and the class probabilities,
plus web/models/<key>_head.json describing the layers between the feature map and the output,
so the browser can compute the Grad-CAM gradient exactly without autodiff.

Run once after retraining:  python scripts/export_web.py
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tensorflow as tf  # noqa: E402
import tf2onnx  # noqa: E402
from tensorflow.keras.applications.densenet import preprocess_input  # noqa: E402

import config  # noqa: E402
import inference as inf  # noqa: E402

OUT = ROOT / "web" / "models"
OUT.mkdir(parents=True, exist_ok=True)


def head_spec(model, layer_name):
    """Layers after `layer_name`, as plain data the browser can run backwards."""
    names = [l.name for l in model.layers]
    spec = []
    for l in model.layers[names.index(layer_name) + 1:]:
        kind = type(l).__name__
        item = {"name": l.name, "kind": kind}
        if kind == "Dense":
            w, b = l.get_weights()
            item.update(activation=l.activation.__name__, w=w.T.round(7).tolist(), b=b.round(7).tolist())
        elif kind == "MaxPooling2D":
            # non-overlapping pooling: each window passes its whole gradient to one pixel, so the
            # spatial mean of the gradient (all Grad-CAM needs) stays exact without knowing which pixel
            assert tuple(l.pool_size) == tuple(l.strides) and l.padding == "valid", "only non-overlapping max pooling"
            item.update(pool=list(l.pool_size))
        elif kind in ("GlobalAveragePooling2D", "Dropout"):
            pass
        else:
            raise ValueError(f"unsupported head layer {l.name} ({kind}): extend the browser gradient")
        spec.append(item)
    return spec


def pack(head):
    """Dense weights as base64 float32 ([units][inputs], row-major): ~2x smaller than JSON numbers."""
    out = []
    for item in head:
        item = dict(item)
        if "w" in item:
            w = np.asarray(item.pop("w"), np.float32)
            item.update(w_b64=base64.b64encode(w.tobytes()).decode(), shape=list(w.shape))
        out.append(item)
    return out


def tf_cam(model, layer_name, x):
    """Reference Grad-CAM from inference.py (TensorFlow autodiff)."""
    fn, _ = inf._build_gradcam(tf, model, layer_name)
    return fn(x)


def js_style_cam(feat, probs, head):
    """Same math the browser runs: backprop the predicted-class probability through the head by hand."""
    k = int(np.argmax(probs))
    grad = probs[k] * (np.eye(len(probs))[k] - probs)  # d softmax_k / d logits
    acts = []  # forward pass to get pre-activation masks
    v = feat
    for item in head:
        if item["kind"] == "MaxPooling2D":
            ph, pw = item["pool"]
            h, w, c = v.shape
            v = v[:h // ph * ph, :w // pw * pw].reshape(h // ph, ph, w // pw, pw, c).max(axis=(1, 3))
        elif item["kind"] == "GlobalAveragePooling2D":
            v = v.mean(axis=(0, 1))
        elif item["kind"] == "Dense":
            z = np.asarray(item["w"]) @ v + np.asarray(item["b"])
            acts.append(z)
            v = np.maximum(z, 0) if item["activation"] == "relu" else z
    dense = [i for i in head if i["kind"] == "Dense"]
    assert dense[-1]["activation"] == "softmax"
    for idx in range(len(dense) - 1, -1, -1):
        if idx < len(dense) - 1 and dense[idx]["activation"] == "relu":
            grad = grad * (acts[idx] > 0)
        grad = np.asarray(dense[idx]["w"]).T @ grad
    assert any(i["kind"] == "GlobalAveragePooling2D" for i in head), "only GAP heads supported"
    weights = grad / (feat.shape[0] * feat.shape[1])  # gradient mass per channel / map size = spatial mean
    cam = np.maximum((feat * weights).sum(-1), 0)
    return cam / (cam.max() + 1e-8)


def main():
    sample = inf.preprocess(inf.load_image((ROOT / "samples" / "glioma_coronal.jpg").read_bytes()))[None]
    for key, spec in inf.MODELS.items():
        model = tf.keras.models.load_model(ROOT / "models" / spec["file"], safe_mode=key != "densenet",
                                           custom_objects={"preprocess_input": preprocess_input})
        layer = config.GRADCAM_LAYERS[key] or inf._last_conv_name(tf, model)
        names = [l.name for l in model.layers]
        print(key, "layer", layer, "after:", [(l.name, type(l).__name__) for l in model.layers[names.index(layer) + 1:]])
        head = head_spec(model, layer)
        two = tf.keras.Model(model.inputs, [model.get_layer(layer).output, model.output])
        sig = (tf.TensorSpec((1, config.IMG_SIZE, config.IMG_SIZE, 3), tf.float32, name="image"),)
        fn = tf.function(lambda x: two(x, training=False), input_signature=sig)
        onnx_path = OUT / f"{key}.onnx"
        tf2onnx.convert.from_function(fn, input_signature=sig, opset=17, output_path=str(onnx_path))
        (OUT / f"{key}_head.json").write_text(json.dumps({"layer": layer, "head": pack(head)}), encoding="utf-8")

        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_path))
        feat, probs = sess.run(None, {sess.get_inputs()[0].name: sample})
        ref_probs, ref_cam = tf_cam(model, layer, sample)
        cam = js_style_cam(feat[0], probs[0], head)
        print(key, "onnx outputs", [o.name for o in sess.get_outputs()], feat.shape,
              "max|dprob|", float(np.abs(probs[0] - ref_probs).max()),
              "max|dcam|", float(np.abs(cam - ref_cam).max()),
              "size MB", round(onnx_path.stat().st_size / 1e6, 1))
        assert np.abs(probs[0] - ref_probs).max() < 1e-3 and np.abs(cam - ref_cam).max() < 1e-2


if __name__ == "__main__":
    main()
