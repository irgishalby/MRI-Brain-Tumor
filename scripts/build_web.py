"""Build the static site (free Hugging Face static Space) into web/.

Pages are rendered once from data/metrics.json and samples/samples.json; the Predict page runs the
models in the visitor's browser (site/predict.js). Models come from scripts/export_web.py (web/models/).

    python scripts/build_web.py          # then open web/ with any static server, or upload it
"""
import hashlib
import inspect
import json
import shutil
import sys
from html import escape
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import inference as inf  # noqa: E402
from pages.layout import BRAND_MARK, DISCLAIMER, NAV, load_metrics, pct  # noqa: E402
from pages.predict import ANATOMY_SVG, CLASS_INFO, credit_html, filled, load_cases, pretty  # noqa: E402
from preprocessing import preprocess_np  # noqa: E402

OUT = ROOT / "web"
SITE = ROOT / "site"
ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/"
OPENCV = "https://cdn.jsdelivr.net/npm/@techstark/opencv-js@4.10.0-release.1/dist/opencv.js"
FILES = {"/": "index.html", "/results": "results.html", "/how-it-works": "how-it-works.html", "/about": "about.html"}


def rel(path: str) -> str:
    """App paths ("/samples/x") -> relative, so the site works under any base URL."""
    return path.lstrip("/") if path and path.startswith("/") and not path.startswith("//") else path


def heading(title, lead=None, level=2):
    cls = "t-display" if level == 1 else "t-h2"
    lead = f'<p class="t-lead m-0">{escape(lead)}</p>' if lead else ""
    return f'<div class="flex flex-col gap-2"><h{level} class="{cls} m-0">{escape(title)}</h{level}>{lead}</div>'


def section(*parts):
    return f'<section class="section">{"".join(parts)}</section>'


def todo(text):
    return f'<div class="todo">Not filled yet: {escape(text)}</div>'


def page(title, current, body, versions, scripts=""):
    links = "".join(f'<a href="{FILES[p]}"{" aria-current=page" if p == current else ""}>{escape(label)}</a>' for p, label, _ in NAV)
    tabs = "".join(f'<a href="{FILES[p]}"{" aria-current=page" if p == current else ""}>'
                   f'<span class="material-icons" aria-hidden="true">{ico}</span>{escape(label)}</a>' for p, label, ico in NAV)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<meta name="description" content="Brain MRI tumor classifier (glioma, meningioma, pituitary, no tumor) with Grad-CAM, running in the browser. Academic project.">
<meta name="theme-color" content="#F3F5F6">
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>🧠</text></svg>">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700&display=swap" rel="stylesheet" media="print" onload="this.media='all'">
<link href="https://fonts.googleapis.com/icon?family=Material+Icons" rel="stylesheet">
<link rel="stylesheet" href="app.css?v={versions['app.css']}">
</head>
<body>
<script>try{{var t=localStorage.getItem("theme");if(t?t==="dark":matchMedia("(prefers-color-scheme: dark)").matches)document.body.classList.add("body--dark")}}catch(e){{}}</script>
<header class="topbar"><div class="topbar-inner">
<a class="brand" href="index.html">{BRAND_MARK}<span>Brain MRI Classifier</span></a>
<nav class="nav" aria-label="Main">{links}</nav>
<button type="button" class="icon-btn theme-btn" aria-label="Switch light or dark theme"><span class="material-icons" aria-hidden="true">contrast</span></button>
</div></header>
<nav class="tabbar" aria-label="Main">{tabs}</nav>
<main class="page enter">
{body}
<footer class="footer"><p>{DISCLAIMER}</p></footer>
</main>
<script src="app.js?v={versions['app.js']}" defer></script>
{scripts}
</body>
</html>
"""


# ---------- Predict ----------

def predict_body(cases):
    groups = [("", [c for c in cases if not c["limitation"]]), ("Known limitations", [c for c in cases if c["limitation"]])]
    case_html = []
    for title, group in groups:
        if not group:
            continue
        if title:
            case_html.append(f'<div><span class="chip warn"><span class="material-icons" aria-hidden="true">report</span>{title}</span>'
                             '<p class="t-tiny m-0 mt-1">Cases where the model fails or looks in the wrong place, shown on purpose.</p></div>')
        items = []
        for c in group:
            first, n = c["images"][0], len(c["images"])
            thumbs = "".join(f'<img src="samples/{escape(s["filename"])}" alt="" loading="lazy">' for s in c["images"])
            cap = f'<p class="t-small m-0">{escape(c["caption"])}</p>' if c["limitation"] and c["caption"] else ""
            items.append(
                f'<div class="case-wrap"><button type="button" class="case" data-case="{escape(c["id"])}" aria-pressed="false" disabled '
                f'aria-label="Analyse example case: {escape(c["name"])}, {n} images">'
                f'<span class="thumbs n{n}">{thumbs}</span><span class="n">{escape(c["name"])}</span>'
                f'</button>{cap}{credit_html({**c, "images": [{**s, "license": None} for s in c["images"]]})}</div>')
        case_html.append(f'<div class="cases" role="group" aria-label="{title or "Example cases"}">{"".join(items)}</div>')
    cases_block = (f'<div class="flex flex-col gap-3"><h2 class="t-h3 m-0">Example cases</h2>'
                   f'{"".join(case_html)}</div>') if cases else ""
    modes = {"densenet": inf.MODELS["densenet"]["name"], "cnn": inf.MODELS["cnn"]["name"], "both": "Compare both"}
    seg = "".join(f'<button type="button" data-mode="{k}" aria-pressed="{str(k == "densenet").lower()}" disabled>{v}</button>'
                  for k, v in modes.items())
    anatomy = "".join(f'<li><button type="button" data-c="{c}" aria-pressed="false"><span class="where">{where}</span>'
                      f'<span class="name">{name}</span><span class="desc">{text}</span></button></li>'
                      for c, (name, where, text) in CLASS_INFO.items())
    return f"""{heading("Brain MRI tumor classifier", level=1)}
<input type="file" id="file" multiple accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp" hidden>
<section class="workstation">
  <div class="flex flex-col gap-6 min-w-0"><div id="input" class="w-full"></div>{cases_block}</div>
  <div class="readout min-w-0">
    <div class="controls"><div class="seg" role="group" aria-label="Model">{seg}</div></div>
    <div id="status"></div>
    <div id="summary" class="flex flex-col gap-5"></div>
  </div>
</section>
<section id="cards" class="cards scroll-mt-24"></section>
<section id="recent" class="section"></section>
{section(heading("What do these classes mean?"),
         f'<div class="anatomy"><ul>{anatomy}</ul>{ANATOMY_SVG}</div>')}
<div id="toast" class="toast" role="status" aria-live="polite" hidden></div>"""


def predict_data(cases, worker_version):
    pre = {k: v.default for k, v in inspect.signature(preprocess_np).parameters.items() if v.default is not inspect.Parameter.empty}
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0, ::-1]  # exact OpenCV JET, as RGB
    size_mb = sum(f.stat().st_size for f in (OUT / "models").glob("*.onnx")) / 1e6
    data = {
        "cfg": {"IMG_SIZE": config.IMG_SIZE, "CLASS_NAMES": inf.CLASS_NAMES, "TUMOR_CLASSES": inf.TUMOR_CLASSES,
                "TUMOR_PROB_THRESHOLD": config.TUMOR_PROB_THRESHOLD, "MIN_CONFIDENCE": config.MIN_CONFIDENCE,
                "HEATMAP_ALPHA": config.HEATMAP_ALPHA, "BRAIN_ERODE_PX": config.BRAIN_ERODE_PX, "SURFACE_PX": config.SURFACE_PX,
                "RELIABILITY_THRESHOLD": config.RELIABILITY_THRESHOLD, "MAX_IMAGES": config.MAX_IMAGES,
                "MAX_UPLOAD_MB": config.MAX_UPLOAD_MB, "RECENT_MAX": config.RECENT_MAX, "PRE": pre},
        "models": {k: v["name"] for k, v in inf.MODELS.items()},
        "short": {"densenet": "DenseNet", "cnn": "CNN"},
        "classes": {c: pretty(c) for c in inf.CLASS_NAMES},
        "cases": [{"id": c["id"], "name": c["name"],
                   "images": [{"filename": s["filename"], "view": s.get("view"), "true_label": s.get("true_label"),
                               "box": s.get("tumor_box")} for s in c["images"]]}
                  for c in cases],
        "jet": lut.tolist(),
        "ortBase": ORT, "ortUrl": ORT + "ort.min.js", "opencvUrl": OPENCV, "workerVersion": worker_version,
        "downloadMb": round(size_mb),
    }
    return json.dumps(data).replace("</", "<\\/")


# ---------- Results ----------

def confusion_table(cm, name):
    labels = [pretty(c) for c in inf.CLASS_NAMES]
    peak = max(max(r) for r in cm)
    lo, hi = np.array([0xE6, 0xEB, 0xEE]), np.array([0x1D, 0x6B, 0x58])
    head = "".join(f"<th scope=col>{escape(lbl)}</th>" for lbl in labels)
    body = ""
    for lbl, row in zip(labels, cm):
        cells = ""
        for v in row:
            t = v / peak if peak else 0
            r, g, b = (lo + (hi - lo) * t).round().astype(int)
            ink = "#fff" if v > peak * 0.45 else "#15191D"
            cells += f'<td style="background:rgb({r},{g},{b});color:{ink}">{v}</td>'
        body += f"<tr><th scope=row>{escape(lbl)}</th>{cells}</tr>"
    return (f'<div class="table-wrap"><table class="cm" aria-label="{escape(name)} confusion matrix">'
            f'<caption>Rows: true class. Columns: predicted class.</caption>'
            f'<thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def results_body(m):
    models = m["models"]
    best_key = min(models, key=lambda k: models[k]["missed_tumors"])
    best, worst = models[best_key], max(models.values(), key=lambda x: x["missed_tumors"])
    out = []

    rows = []
    for k, mod in sorted(models.items(), key=lambda kv: kv[1]["missed_tumors"]):
        dots = "".join(f'<i style="--i:{i}"></i>' for i in range(mod["missed_tumors"]))
        rows.append(f'<div class="miss-row"><div class="who"><b>{mod["missed_tumors"]}</b>{escape(mod["name"])}</div>'
                    f'<div class="dots{" best" if k == best_key else ""}" role="img" aria-label="{mod["missed_tumors"]} missed tumors">{dots}</div></div>')
    total = m.get("tumor_scans_in_test")
    note = f'<p class="t-small m-0">Each dot is one tumor scan labelled as no tumor, out of {total:,} tumor scans in the test split.</p>' if total else ""
    out.append(section(heading(f"{best['name']} missed {best['missed_tumors']} tumors. The {worst['name']} missed {worst['missed_tumors']}.",
                               m.get("missed_tumors_note"), level=1), f'<div class="misses">{"".join(rows)}{note}</div>'))

    metrics = [
        ("Accuracy", "accuracy", pct, max), ("Macro precision", "macro_precision", lambda v: f"{v:.3f}", max),
        ("Macro recall", "macro_recall", lambda v: f"{v:.3f}", max), ("Macro F1", "macro_f1", lambda v: f"{v:.3f}", max),
        ("ROC-AUC", "roc_auc", lambda v: f"{v:.3f}", max), ("Missed tumors", "missed_tumors", str, min),
        ("Attention inside brain", "attention_inside_brain", pct, max), ("Parameters", "params", lambda v: f"{v:,}", None),
        ("Time per image", "ms_per_image", lambda v: f"{v:.1f} ms", min),
    ]
    metrics = [x for x in metrics if all(x[1] in v for v in models.values())]
    head = "".join(f"<th scope=col>{escape(v['name'])}</th>" for v in models.values())
    body = ""
    for label, key, fmt, better in metrics:
        win = better(v[key] for v in models.values()) if better else None
        cells = "".join(f'<td class="{"win" if v[key] == win else ""}">{fmt(v[key])}</td>' for v in models.values())
        body += f"<tr><th scope=row>{label}</th>{cells}</tr>"
    out.append(section(heading("Side by side", "Test split, 1,584 images the models never trained on."),
                       f'<div class="table-wrap"><table class="table"><thead><tr><th scope=col>Metric</th>{head}</tr></thead>'
                       f'<tbody>{body}</tbody></table></div>'
                       f'<p class="t-small m-0">The better value in each row is highlighted. {escape(m.get("table_note", ""))}</p>'))

    cms = []
    for key, mod in models.items():
        cm = m["confusion_matrices"].get(key)
        inner = (f'<img class="w-full rounded-lg" src="{escape(rel("/" + cm))}" alt="{escape(mod["name"])} confusion matrix">' if isinstance(cm, str)
                 else confusion_table(cm, mod["name"]) if cm else todo(f"confusion_matrices.{key} in data/metrics.json"))
        cms.append(f'<div class="flex flex-col gap-2 min-w-0"><h3 class="t-h3 m-0">{escape(mod["name"])}</h3>{inner}</div>')
    out.append(section(heading("Where the mistakes are"),
                       f'<div class="grid-2">{"".join(cms)}</div>'))

    recall = m["per_class_recall"]
    if not any(recall.get(k) for k in models):
        inner = todo("per_class_recall in data/metrics.json")
    else:
        classes = [c for c in inf.CLASS_NAMES if any(c in (recall.get(k) or {}) for k in models)]
        rows = []
        for c in classes:
            bars = "".join(f'<div class="bar-row{" top" if k == best_key else ""}"><span class="t-small">{escape(models[k]["name"])}</span>'
                           f'<div class="bar"><span style="--p:{recall[k][c] * 100:.1f}%"></span></div>'
                           f'<span class="v">{pct(recall[k][c])}</span></div>' for k in models if recall.get(k))
            rows.append(f'<div class="flex flex-col gap-2"><h3 class="t-h3 m-0">{pretty(c)}</h3><div class="bars">{bars}</div></div>')
        inner = f'<div class="grid-2">{"".join(rows)}</div>'
    if recall.get("note"):
        inner += f'<p class="t-body muted m-0">{escape(recall["note"])}</p>'
    out.append(section(heading("Recall per class", "Of all scans of a class, the share the model found."), inner))

    fix = m.get("preprocessing_fix")
    if fix:
        rows = "".join(f'<tr><th scope=row>{escape(models[k]["name"])}</th><td>{pct(fix[k]["accuracy"][0])}</td>'
                       f'<td class="win">{pct(fix[k]["accuracy"][1])}</td><td>{fix[k]["missed_tumors"][0]}</td>'
                       f'<td class="win">{fix[k]["missed_tumors"][1]}</td></tr>' for k in models if k in fix)
        out.append(section(heading("Before vs after the preprocessing fix", fix.get("description")),
                           '<div class="table-wrap"><table class="table"><thead><tr><th scope=col>Model</th>'
                           '<th scope=col>Accuracy v1</th><th scope=col>Accuracy v2</th>'
                           '<th scope=col>Missed tumors v1</th><th scope=col>Missed tumors v2</th></tr></thead>'
                           f'<tbody>{rows}</tbody></table></div>'))

    ext = m["external_test"]
    parts = [heading("External test", ext.get("description"))]
    if not any(ext.get(k) for k in models):
        parts.append(todo("external_test in data/metrics.json (run python scripts/evaluate_samples.py)"))
    else:
        cells = "".join(f'<div class="flex flex-col"><span class="t-display">{ext[k]["correct"]}/{ext[k]["total"]}</span>'
                        f'<span class="muted">correct, {escape(models[k]["name"])}</span></div>' for k in models if ext.get(k))
        parts.append(f'<div class="flex flex-wrap gap-12">{cells}</div>')
        if ext.get("images"):
            def cell(r, k):
                x = r[k]
                mark = '<span class="ok-mark">✓</span>' if x["correct"] else '<span class="bad-mark">✗</span>'
                return f'<td>{mark} {pretty(x["pred"])} <span class="muted">{pct(x["confidence"])}</span></td>'
            detail = all("densenet_detail" in r for r in ext["images"])
            body = "".join(
                f'<tr><th scope=row>{pretty(r["true_label"])}{", " + escape(r["view"]) if r.get("view") else ""}'
                f'{" *" if r.get("in_dataset") else ""}</th>{cell(r, "cnn")}{cell(r, "densenet")}'
                f'<td>{pct(r["densenet"]["attention"])}</td>'
                f'{"<td>" + pct(r["densenet_detail"]["attention"]) + "</td>" if detail else ""}</tr>' for r in ext["images"])
            parts.append('<div class="table-wrap"><table class="table ext"><thead><tr><th scope=col>Image (true label)</th>'
                         f'<th scope=col>{escape(models["cnn"]["name"])}</th><th scope=col>{escape(models["densenet"]["name"])}</th>'
                         '<th scope=col>Attention in brain</th>'
                         f'{"<th scope=col>Earlier layer (14×14)</th>" if detail else ""}</tr></thead>'
                         f'<tbody>{body}</tbody></table></div>')
        if ext.get("note"):
            parts.append(f'<p class="t-body muted m-0">{escape(ext["note"])}</p>')
    out.append(section(*parts))
    return "\n".join(out)


# ---------- How it works / About ----------

def how_body(m):
    how = m["how_it_works"]
    out = []
    steps = "".join(f"<li><div><b>{escape(s['step'])}</b><span class='t-small'>{escape(s['detail'])}</span></div></li>" for s in how["pipeline"])
    out.append(section(heading("How it works", level=1),
                       f'<ol class="steps">{steps}</ol>'))
    items = "".join(f"<div><dt>{escape(c['title'])}</dt><dd>{escape(c['text'])}</dd></div>" for c in how["concepts"])
    out.append(section(heading("Key ideas"), f'<dl class="defs">{items}</dl>'))

    curves = [heading("Training curves")]
    for key, mod in m["models"].items():
        h = m["history"].get(key)
        curves.append(f'<h3 class="t-h3 m-0">{escape(mod["name"])}</h3>')
        if mod.get("training"):
            curves.append(f'<p class="t-body muted m-0">{escape(mod["training"])}</p>')
        curves.append(f'<img class="w-full rounded-lg" src="{escape(rel("/" + h))}" alt="{escape(mod["name"])} training curves" loading="lazy">'
                      if isinstance(h, str) else todo(f"history.{key} as a figure path in data/metrics.json"))
    out.append(section(*curves))

    parts = [heading(how.get("gallery_title", "Where the model looked"),
                     how.get("gallery_lead", "Drag across each scan to compare the heatmap with the original."))]
    if not how["gallery"]:
        parts.append(todo("how_it_works.gallery in data/metrics.json (images in assets/)"))
    for correct, title in ((True, "Right answers"), (False, "Missed tumors")):
        group = [g for g in how["gallery"] if bool(g.get("correct")) == correct]
        if not group:
            continue
        figs = "".join(
            f'<figure><div class="viewer"><div class="cmp">'
            f'<img src="{escape(rel("/" + g["orig"]))}" alt="Original scan" loading="lazy">'
            f'<img class="top" src="{escape(rel("/" + g["cam"]))}" alt="Grad-CAM overlay" loading="lazy">'
            '<div class="handle"></div><div class="knob"><span class="material-icons" aria-hidden="true">swap_horiz</span></div>'
            f'<input type="range" min="0" max="100" value="50" aria-label="Compare heatmap and original: {escape(g["title"])}">'
            f'</div></div><figcaption><b>{escape(g["title"])}</b><br>{escape(g.get("caption", ""))}</figcaption></figure>'
            for g in group)
        parts.append(f'<h3 class="t-h3 m-0">{title}</h3><div class="gallery">{figs}</div>')
    out.append(section(*parts))
    items = "".join(f"<li>{escape(x)}</li>" for x in how["what_i_tried"])
    out.append(section(heading("What I tried"), f'<div class="prose"><ol>{items}</ol></div>'))
    return "\n".join(out)


def about_body(m):
    a = m["about"]
    links = []
    for link in a["links"]:
        ico = f'<span class="material-icons" aria-hidden="true">{escape(link.get("icon", "link"))}</span>'
        if link.get("url"):
            links.append(f'<a class="btn btn-ghost" href="{escape(rel(link["url"]))}" target="_blank" rel="noopener">{ico}{escape(link["label"])}</a>')
        else:
            links.append(f'<button type="button" class="btn btn-ghost" disabled>{ico}{escape(link["label"])} (coming soon)</button>')
    out = [section(heading("About this project", level=1),
                   f'<div class="flex flex-wrap gap-3">{"".join(links)}</div>')]
    for title, text in (("The problem", a["problem"]), ("Limitations", a["limitations"])):
        body = (f"<ul>{''.join(f'<li>{escape(x)}</li>' for x in text)}</ul>" if isinstance(text, list) else f"<p>{escape(text)}</p>")
        out.append(section(heading(title), f'<div class="prose">{body}</div>'))
    more = f' <a href="{escape(a["dataset_url"])}" target="_blank" rel="noopener">View it on Kaggle</a>.' if a.get("dataset_url") else ""
    out.append(section(heading("Dataset"), f'<div class="prose"><p>{escape(a["dataset"])}{more}</p></div>'))
    items = "".join(f'<li><a href="{escape(c["url"])}" target="_blank" rel="noopener">{escape(c["label"])}</a></li>' if c.get("url")
                    else f"<li>{escape(c['label'])}</li>" for c in a["credits"])
    out.append(section(heading("Credits"), f'<div class="prose"><ul>{items}</ul></div>'))
    return "\n".join(out)


# ---------- build ----------

def write(name, text):
    (OUT / name).write_text(text, encoding="utf-8")
    return hashlib.sha1(text.encode()).hexdigest()[:8]


def main():
    missing = [k for k in inf.MODELS if not (OUT / "models" / f"{k}.onnx").is_file()]
    if missing:
        sys.exit(f"web/models/ is missing {missing}: run python scripts/export_web.py first")
    m, cases = load_metrics(), load_cases()

    versions = {
        "app.css": write("app.css", (ROOT / "static" / "app.css").read_text(encoding="utf-8") + "\n" + (SITE / "site.css").read_text(encoding="utf-8")),
        "app.js": write("app.js", (SITE / "app.js").read_text(encoding="utf-8")),
        "explain.js": write("explain.js", (SITE / "explain.js").read_text(encoding="utf-8")),
        "predict.js": write("predict.js", (SITE / "predict.js").read_text(encoding="utf-8")),
        "worker.js": write("worker.js", (SITE / "worker.js").read_text(encoding="utf-8")),
    }
    shutil.copy(SITE / "README.md", OUT / "README.md")
    for sub in ("samples", "assets"):
        shutil.copytree(ROOT / sub, OUT / sub, dirs_exist_ok=True, ignore=shutil.ignore_patterns("README.md", "samples.json", ".gitkeep"))
    (OUT / "notebook").mkdir(exist_ok=True)
    shutil.copy(ROOT / "notebook" / "MRI_Brain_Tumor.html", OUT / "notebook" / "MRI_Brain_Tumor.html")

    scripts = (f'<script type="application/json" id="app-data">{predict_data(cases, versions["worker.js"])}</script>\n'
               f'<script src="{ORT}ort.min.js" defer></script>\n<script src="explain.js?v={versions["explain.js"]}" defer></script>\n'
               f'<script src="predict.js?v={versions["predict.js"]}" defer></script>')
    write("index.html", page("Brain MRI Tumor Classifier", "/", predict_body(cases), versions, scripts))
    write("results.html", page("Results · Brain MRI Tumor Classifier", "/results", results_body(m), versions))
    write("how-it-works.html", page("How it works · Brain MRI Tumor Classifier", "/how-it-works", how_body(m), versions))
    write("about.html", page("About · Brain MRI Tumor Classifier", "/about", about_body(m), versions))
    print("built", OUT, sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
