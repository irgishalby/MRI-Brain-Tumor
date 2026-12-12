"""Run every sample in samples/samples.json through both models and write data/metrics.json -> external_test.

Also prints the Grad-CAM feature-map shapes and per-image timing, as a check that the real models load.
Usage (from the project root): python scripts/evaluate_samples.py
"""
import datetime
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import inference as inf  # noqa: E402
from pages.predict import load_samples  # noqa: E402

METRICS = ROOT / "data" / "metrics.json"

t0 = time.perf_counter()
inf._load_all()  # synchronous load (the app does this in a background thread)
print(f"models loaded in {time.perf_counter() - t0:.0f} s: {inf._status}")
if any(inf.status(k) != "ready" for k in inf.MODELS):
    sys.exit("a model failed to load; external_test not written")
for (key, layer), shape in inf.gradcam_shapes().items():
    print(f"Grad-CAM {key:<8} {layer:<22} {shape}")

runs = [("cnn", False), ("densenet", False), ("densenet", True)]  # (model, detail layer)
rows, timings = [], []
for s in load_samples():
    img = inf.load_image((ROOT / "samples" / s["filename"]).read_bytes())
    pre = inf.preprocess(img)
    row = {k: s.get(k) for k in ("filename", "case_id", "view", "true_label")}
    row["in_dataset"] = bool(s.get("in_dataset"))
    for key, detail in runs:
        t = time.perf_counter()
        r = inf.predict(img, key, pre, detail=detail)
        timings.append((key, detail, (time.perf_counter() - t) * 1000))
        out = {"layer": r["gradcam_layer"] or "last Conv2D", "attention": round(r["attention"], 3)}
        if not detail:  # detail mode changes only the heatmap, not the prediction
            out.update(pred=r["label"], confidence=round(r["confidence"], 4), correct=r["label"] == s["true_label"])
        row[f"{key}_detail" if detail else key] = out
    rows.append(row)

m = json.loads(METRICS.read_text(encoding="utf-8"))
ext = m.setdefault("external_test", {})
ext["generated"] = datetime.date.today().isoformat()
ext["images"] = rows
for key in inf.MODELS:
    ext[key] = {"correct": sum(r[key]["correct"] for r in rows), "total": len(rows),
                "correct_outside_dataset": sum(r[key]["correct"] for r in rows if not r["in_dataset"]),
                "total_outside_dataset": sum(not r["in_dataset"] for r in rows)}
METRICS.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

# report
print(f"\n{'image':<26}{'true':<12}{'CNN':<24}{'DenseNet':<24}{'att relu':>9}{'att conv4':>10}")
for r in rows:
    cell = lambda k: f"{r[k]['pred']} {r[k]['confidence']:.0%} {'OK' if r[k]['correct'] else 'WRONG'}"  # noqa: E731
    print(f"{r['filename']:<26}{r['true_label']:<12}{cell('cnn'):<24}{cell('densenet'):<24}"
          f"{r['densenet']['attention']:>9.0%}{r['densenet_detail']['attention']:>10.0%}")
for key in inf.MODELS:
    e = ext[key]
    print(f"{inf.MODELS[key]['name']}: {e['correct']}/{e['total']} correct "
          f"({e['correct_outside_dataset']}/{e['total_outside_dataset']} outside the Kaggle dataset)")
for key, detail in runs:
    ms = [t for k, d, t in timings if (k, d) == (key, detail)]
    print(f"predict() incl. Grad-CAM, {key}{' detail' if detail else ''}: first {ms[0]:.0f} ms, median {sorted(ms)[len(ms) // 2]:.0f} ms")
print(f"wrote {METRICS.relative_to(ROOT)} -> external_test")
