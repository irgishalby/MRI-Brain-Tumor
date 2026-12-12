"""Page 2 - Results: everything comes from data/metrics.json."""
from html import escape

from nicegui import ui

import inference as inf
from pages.layout import frame, heading, html, load_metrics, pct, todo
from pages.predict import pretty

AXIS = "#7C8590"  # mid grey: readable on both light and dark backgrounds


def confusion_chart(cm: list[list[int]], name: str):
    labels = [pretty(c) for c in inf.CLASS_NAMES]
    data = [[j, i, v] for i, row in enumerate(cm) for j, v in enumerate(row)]
    peak = max(max(r) for r in cm)
    ui.echart({
        "backgroundColor": "transparent",
        "aria": {"enabled": True, "label": {"description": f"{name} confusion matrix"}},
        "tooltip": {"position": "top"},
        "grid": {"left": 96, "right": 8, "top": 8, "bottom": 64},
        "xAxis": {"type": "category", "data": labels, "name": "Predicted", "nameLocation": "middle", "nameGap": 44,
                  "axisLabel": {"color": AXIS, "interval": 0, "fontSize": 11}, "nameTextStyle": {"color": AXIS},
                  "axisLine": {"show": False}, "axisTick": {"show": False}},
        "yAxis": {"type": "category", "data": labels, "inverse": True, "name": "True", "nameTextStyle": {"color": AXIS},
                  "axisLabel": {"color": AXIS, "fontSize": 11}, "axisLine": {"show": False}, "axisTick": {"show": False}},
        "visualMap": {"min": 0, "max": peak, "show": False, "inRange": {"color": ["#E6EBEE", "#1D6B58"]}},
        "series": [{"type": "heatmap", "data": data, "itemStyle": {"borderColor": "transparent", "borderWidth": 3, "borderRadius": 6},
                    "label": {"show": True, "fontWeight": 600,
                              ":color": f"p => p.value[2] > {peak} * 0.45 ? '#fff' : '#15191D'"}}],
    }).classes("chart")


@ui.page("/results")
def results_page():
    m = load_metrics()
    models = m["models"]
    best_key = min(models, key=lambda k: models[k]["missed_tumors"])
    best, worst = models[best_key], max(models.values(), key=lambda x: x["missed_tumors"])

    with frame("/results"):
        with ui.element("section").classes("section"):
            heading(f"{best['name']} missed {best['missed_tumors']} tumors. "
                    f"The {worst['name']} missed {worst['missed_tumors']}.", m.get("missed_tumors_note"), level=1)
            rows = []
            for k, mod in sorted(models.items(), key=lambda kv: kv[1]["missed_tumors"]):
                dots = "".join(f'<i style="--i:{i}"></i>' for i in range(mod["missed_tumors"]))
                rows.append(f'<div class="miss-row"><div class="who"><b>{mod["missed_tumors"]}</b>{escape(mod["name"])}</div>'
                            f'<div class="dots{" best" if k == best_key else ""}" role="img" '
                            f'aria-label="{mod["missed_tumors"]} missed tumors">{dots}</div></div>')
            total = m.get("tumor_scans_in_test")
            note = f'<p class="t-small m-0">Each dot is one tumor scan labelled as no tumor, out of {total:,} tumor scans in the test split.</p>' if total else ""
            html(f'<div class="misses">{"".join(rows)}{note}</div>')

        with ui.element("section").classes("section"):
            heading("Side by side", "Test split, 1,584 images the models never trained on.")
            metrics = [
                ("Accuracy", "accuracy", pct, max),
                ("Macro precision", "macro_precision", lambda v: f"{v:.3f}", max),
                ("Macro recall", "macro_recall", lambda v: f"{v:.3f}", max),
                ("Macro F1", "macro_f1", lambda v: f"{v:.3f}", max),
                ("ROC-AUC", "roc_auc", lambda v: f"{v:.3f}", max),
                ("Missed tumors", "missed_tumors", str, min),
                ("Attention inside brain", "attention_inside_brain", pct, max),
                ("Parameters", "params", lambda v: f"{v:,}", None),
                ("Time per image", "ms_per_image", lambda v: f"{v:.1f} ms", min),
            ]
            metrics = [x for x in metrics if all(x[1] in v for v in models.values())]
            head = "".join(f"<th scope=col>{escape(v['name'])}</th>" for v in models.values())
            body = ""
            for label, key, fmt, better in metrics:
                win = better(v[key] for v in models.values()) if better else None
                cells = "".join(f'<td class="{"win" if v[key] == win else ""}">{fmt(v[key])}</td>' for v in models.values())
                body += f"<tr><th scope=row>{label}</th>{cells}</tr>"
            html(f'<div class="table-wrap"><table class="table"><thead><tr><th scope=col>Metric</th>{head}</tr></thead>'
                 f'<tbody>{body}</tbody></table></div>'
                 f'<p class="t-small m-0">The better value in each row is highlighted. {escape(m.get("table_note", ""))}</p>')

        with ui.element("section").classes("section"):
            heading("Where the mistakes are", "Rows are the true class, columns what the model predicted.")
            with ui.element("div").classes("grid-2"):
                for key, mod in models.items():
                    with ui.element("div").classes("flex flex-col gap-2 min-w-0"):
                        html(escape(mod["name"]), tag="h3").classes("t-h3 m-0")
                        cm = m["confusion_matrices"].get(key)
                        if isinstance(cm, str):
                            ui.image(f"/{cm}").classes("w-full rounded-lg").props(f'alt="{mod["name"]} confusion matrix"')
                        elif cm:
                            confusion_chart(cm, mod["name"])
                        else:
                            todo(f"confusion_matrices.{key} in data/metrics.json")

        with ui.element("section").classes("section"):
            recall = m["per_class_recall"]
            heading("Recall per class", "Of all scans of a class, the share the model found.")
            if not any(recall.get(k) for k in models):
                todo("per_class_recall in data/metrics.json")
            else:
                classes = [c for c in inf.CLASS_NAMES if any(c in (recall.get(k) or {}) for k in models)]
                rows = []
                for c in classes:
                    bars = "".join(
                        f'<div class="bar-row{" top" if k == best_key else ""}"><span class="t-small">{escape(models[k]["name"])}</span>'
                        f'<div class="bar"><span style="--p:{recall[k][c] * 100:.1f}%"></span></div>'
                        f'<span class="v">{pct(recall[k][c])}</span></div>' for k in models if recall.get(k))
                    rows.append(f'<div class="flex flex-col gap-2"><h3 class="t-h3 m-0">{pretty(c)}</h3><div class="bars">{bars}</div></div>')
                html(f'<div class="grid-2">{"".join(rows)}</div>')
            if recall.get("note"):
                html(escape(recall["note"]), tag="p").classes("t-body muted m-0")

        fix = m.get("preprocessing_fix")
        if fix:
            with ui.element("section").classes("section"):
                heading("Before vs after the preprocessing fix", fix.get("description"))
                rows = "".join(
                    f'<tr><th scope=row>{escape(models[k]["name"])}</th>'
                    f'<td>{pct(fix[k]["accuracy"][0])}</td><td class="win">{pct(fix[k]["accuracy"][1])}</td>'
                    f'<td>{fix[k]["missed_tumors"][0]}</td><td class="win">{fix[k]["missed_tumors"][1]}</td></tr>'
                    for k in models if k in fix)
                html('<div class="table-wrap"><table class="table"><thead><tr><th scope=col>Model</th>'
                     '<th scope=col>Accuracy v1</th><th scope=col>Accuracy v2</th>'
                     '<th scope=col>Missed tumors v1</th><th scope=col>Missed tumors v2</th></tr></thead>'
                     f'<tbody>{rows}</tbody></table></div>')

        with ui.element("section").classes("section"):
            ext = m["external_test"]
            heading("External test", ext.get("description"))
            if not any(ext.get(k) for k in models):
                todo("external_test in data/metrics.json (run python scripts/evaluate_samples.py)")
            else:
                cells = "".join(
                    f'<div class="flex flex-col"><span class="t-display">{ext[k]["correct"]}/{ext[k]["total"]}</span>'
                    f'<span class="muted">correct, {escape(models[k]["name"])}</span></div>' for k in models if ext.get(k))
                html(f'<div class="flex flex-wrap gap-12">{cells}</div>')
                if ext.get("images"):
                    def cell(r, k):
                        x = r[k]
                        mark = '<span class="ok-mark">✓</span>' if x["correct"] else '<span class="bad-mark">✗</span>'
                        return f'<td>{mark} {pretty(x["pred"])} <span class="muted">{pct(x["confidence"])}</span></td>'
                    body = "".join(
                        f'<tr><th scope=row>{pretty(r["true_label"])}{", " + escape(r["view"]) if r.get("view") else ""}'
                        f'{" *" if r.get("in_dataset") else ""}</th>'
                        f'{cell(r, "cnn")}{cell(r, "densenet")}'
                        f'<td>{pct(r["densenet"]["attention"])}</td><td>{pct(r["densenet_detail"]["attention"])}</td></tr>'
                        for r in ext["images"])
                    html('<div class="table-wrap"><table class="table ext"><thead><tr><th scope=col>Image (true label)</th>'
                         f'<th scope=col>{escape(models["cnn"]["name"])}</th><th scope=col>{escape(models["densenet"]["name"])}</th>'
                         '<th scope=col>Attention in brain</th><th scope=col>Detail mode</th></tr></thead>'
                         f'<tbody>{body}</tbody></table></div>')
                if ext.get("note"):
                    html(escape(ext["note"]), tag="p").classes("t-body muted m-0")
