"""Page 3 - How it works: pipeline, key ideas, training curves, Grad-CAM gallery, what didn't work."""
from html import escape

from nicegui import ui

from pages.layout import frame, heading, html, load_metrics, todo

AXIS = "#7C8590"


def history_chart(title: str, h: dict, keys: tuple[str, str], percent: bool):
    epochs = list(range(1, len(h[keys[0]]) + 1))
    marks = []
    if h.get("stage_break"):
        marks.append({"xAxis": h["stage_break"], "label": {"formatter": "fine-tuning", "color": AXIS}})
    if h.get("best_epoch"):
        marks.append({"xAxis": h["best_epoch"], "label": {"formatter": "best", "color": AXIS}})
    ui.echart({
        "backgroundColor": "transparent",
        "title": {"text": title, "left": 0, "top": 0, "textStyle": {"fontSize": 14, "color": AXIS, "fontWeight": 600}},
        "tooltip": {"trigger": "axis", "valueFormatter": ":v => " + ("(v * 100).toFixed(1) + '%'" if percent else "v.toFixed(3)")},
        "legend": {"top": 0, "right": 0, "textStyle": {"color": AXIS}, "itemWidth": 18},
        "grid": {"left": 44, "right": 12, "top": 44, "bottom": 28},
        "xAxis": {"type": "category", "data": epochs, "axisLabel": {"color": AXIS}, "axisLine": {"lineStyle": {"color": AXIS}}},
        "yAxis": {"type": "value", "scale": True, "axisLabel": {"color": AXIS, ":formatter": "v => " + ("Math.round(v * 100) + '%'" if percent else "v")},
                  "splitLine": {"lineStyle": {"color": "rgba(124,133,144,.2)"}}},
        "color": ["#1D6B58", "#C27A12"],
        "series": [{"name": "validation" if k.startswith("val") else "training", "type": "line", "data": h[k], "showSymbol": False,
                    "lineStyle": {"width": 2, "type": "dashed" if k.startswith("val") else "solid"},
                    **({"markLine": {"symbol": "none", "silent": True, "data": marks, "lineStyle": {"color": AXIS, "type": "dotted"}}}
                       if i == 0 and marks else {})}
                   for i, k in enumerate(keys) if k in h],
    }).classes("w-full h-64")


@ui.page("/how-it-works")
def how_page():
    m = load_metrics()
    how = m["how_it_works"]
    with frame("/how-it-works"):
        with ui.element("section").classes("section"):
            heading("How it works", f"From raw scans to a prediction in {len(how['pipeline'])} steps.", level=1)
            steps = "".join(f"<li><div><b>{escape(s['step'])}</b><span class='t-small'>{escape(s['detail'])}</span></div></li>"
                            for s in how["pipeline"])
            html(f'<ol class="steps">{steps}</ol>')

        with ui.element("section").classes("section"):
            heading("Key ideas")
            items = "".join(f"<div><dt>{escape(c['title'])}</dt><dd>{escape(c['text'])}</dd></div>" for c in how["concepts"])
            html(f'<dl class="defs">{items}</dl>')

        with ui.element("section").classes("section"):
            heading("Training curves", "Solid line is training, dashed is validation.")
            for key, mod in m["models"].items():
                h = m["history"].get(key)
                html(escape(mod["name"]), tag="h3").classes("t-h3 m-0")
                if mod.get("training"):
                    html(escape(mod["training"]), tag="p").classes("t-body muted m-0")
                if isinstance(h, str):  # figure exported from the notebook instead of per-epoch numbers
                    ui.image(f"/{h}").classes("w-full rounded-lg").props(f'alt="{mod["name"]} training curves"')
                    continue
                if not h:
                    todo(f"history.{key} in data/metrics.json (per-epoch accuracy and loss)")
                    continue
                with ui.element("div").classes("grid-2"):
                    history_chart("Accuracy", h, ("accuracy", "val_accuracy"), True)
                    history_chart("Loss", h, ("loss", "val_loss"), False)

        with ui.element("section").classes("section"):
            heading(how.get("gallery_title", "Where the model looked"),
                    how.get("gallery_lead", "Drag across each scan to compare the heatmap with the original."))
            if not how["gallery"]:
                todo("how_it_works.gallery in data/metrics.json (images in assets/)")
            else:
                for correct, title in ((True, "Right answers"), (False, "Missed tumors")):
                    group = [g for g in how["gallery"] if bool(g.get("correct")) == correct]
                    if not group:
                        continue
                    html(title, tag="h3").classes("t-h3 m-0")
                    figs = "".join(
                        f'<figure><div class="viewer"><div class="cmp">'
                        f'<img src="/{escape(g["orig"])}" alt="Original scan" loading="lazy">'
                        f'<img class="top" src="/{escape(g["cam"])}" alt="Grad-CAM overlay" loading="lazy">'
                        '<div class="handle"></div><div class="knob"><span class="material-icons" aria-hidden="true">swap_horiz</span></div>'
                        f'<input type="range" min="0" max="100" value="50" aria-label="Compare heatmap and original: {escape(g["title"])}">'
                        f'</div></div><figcaption><b>{escape(g["title"])}</b><br>{escape(g.get("caption", ""))}</figcaption></figure>'
                        for g in group)
                    html(f'<div class="gallery">{figs}</div>')

        with ui.element("section").classes("section"):
            heading("What I tried")
            items = "".join(f"<li>{escape(x)}</li>" for x in how["what_i_tried"])
            html(f'<div class="prose"><ol>{items}</ol></div>')
