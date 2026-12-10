"""Page 1 - Predict: drop a scan or pick a sample; scan viewer with Grad-CAM compare slider + readout."""
import base64
import io
import json
import logging
from html import escape

from nicegui import app, run, ui

import inference as inf
from pages.layout import ROOT, frame, heading, html, pct

TRIAGE_THRESHOLD = 0.70  # below this top confidence, always recommend referral
RECENT_MAX = 5
SAMPLES_DIR = ROOT / "samples"
log = logging.getLogger(__name__)

CLASS_INFO = {  # name, location, plain-language description
    "glioma": ("Glioma", "Inside the brain",
               "Grows from the brain's support (glial) cells, inside brain tissue. "
               "Often has irregular borders and can be aggressive."),
    "meningioma": ("Meningioma", "On the brain's surface",
                   "Grows from the membranes covering the brain (meninges), outside brain tissue. "
                   "Usually benign, with well-defined borders."),
    "pituitary": ("Pituitary tumor", "At the base of the brain",
                  "Grows in the pituitary gland at the base of the brain. "
                  "Usually benign, but can affect hormones and vision."),
    "notumor": ("No tumor", "Normal scan", "A normal scan with no visible mass."),
}

ANATOMY_SVG = """<svg viewBox="0 0 220 200" role="img" aria-label="Side view of the head showing where each tumor type grows">
<ellipse class="skull" cx="110" cy="92" rx="92" ry="78"/>
<ellipse class="mening" cx="110" cy="92" rx="82" ry="68"/>
<ellipse class="tissue" cx="110" cy="90" rx="76" ry="62"/>
<path class="stem" d="M100 140 q10 10 20 0 l-2 46 h-16 z"/>
<circle class="mk glioma" cx="84" cy="80" r="6"/>
<circle class="mk meningioma" cx="160" cy="44" r="6"/>
<circle class="mk pituitary" cx="110" cy="134" r="6"/>
<text class="glioma" x="54" y="66">inside tissue</text>
<text class="meningioma" x="128" y="28">on the surface</text>
<text class="pituitary" x="122" y="128">at the base</text>
</svg>"""


def pretty(cls: str) -> str:
    return CLASS_INFO.get(cls, (cls,))[0]


def load_samples() -> list[dict]:
    try:
        items = json.loads((SAMPLES_DIR / "samples.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [s for s in items if s.get("filename") and (SAMPLES_DIR / s["filename"]).is_file()]


def data_url(img, size: int | None = None, quality: int = 88) -> str:
    if size:
        img = img.copy()
        img.thumbnail((size, size))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def needs_referral(r: dict) -> bool:
    return r["label"] in inf.TUMOR_CLASSES or r["confidence"] < TRIAGE_THRESHOLD


def bars_html(r: dict) -> str:
    rows = []
    for cls in sorted(inf.CLASS_NAMES, key=lambda c: -r["probs"][c]):
        p = r["probs"][cls]
        top = " top" if cls == r["label"] else ""
        rows.append(f'<div class="bar-row{top}"><span>{pretty(cls)}</span>'
                    f'<div class="bar" role="img" aria-label="{pretty(cls)} {pct(p)}"><span style="--p:{p * 100:.1f}%"></span></div>'
                    f'<span class="v">{pct(p)}</span></div>')
    return f'<div class="bars">{"".join(rows)}</div>'


def truth_chip(r: dict, true_label: str | None) -> str:
    if not true_label:
        return ""
    if r["label"] == true_label:
        return '<span class="chip ok"><span class="material-icons" aria-hidden="true">check</span>Correct</span>'
    return (f'<span class="chip bad"><span class="material-icons" aria-hidden="true">close</span>'
            f'Wrong, the label is {pretty(true_label).lower()}</span>')


def triage_html(r: dict) -> str:
    if needs_referral(r):
        why = "tumor predicted" if r["label"] in inf.TUMOR_CLASSES else f"confidence under {TRIAGE_THRESHOLD:.0%}"
        return ('<div class="triage" role="status"><span class="material-icons" aria-hidden="true">priority_high</span>'
                f'<span>Priority referral to radiologist recommended<br><span class="t-small" style="color:inherit;font-weight:500">'
                f'Reason: {why}.</span></span></div>')
    return ('<div class="triage clear" role="status"><span class="material-icons" aria-hidden="true">check_circle</span>'
            '<span>No priority flag: confident no-tumor result.</span></div>')


@ui.page("/")
async def predict_page():
    state = {"image": None, "sample": None, "results": {}, "view": "densenet", "busy": False, "preview": None}
    samples = load_samples()
    sample_buttons: dict[str, ui.element] = {}

    with frame("/"):
        heading("Brain MRI tumor classifier", "AI-assisted brain MRI screening, an academic project", level=1)

        upload = ui.upload(auto_upload=True, max_files=1, max_file_size=10 * 1024 * 1024) \
            .props('accept=".jpg,.jpeg,.png,image/jpeg,image/png"').classes("hidden")

        with ui.element("section").classes("workstation"):
            with ui.element("div").classes("flex flex-col gap-5 min-w-0"):
                viewer_box = ui.element("div").classes("w-full scroll-mt-24")
                if samples:
                    with ui.element("div").classes("flex flex-col gap-2"):
                        html("Try a sample scan", tag="h2").classes("t-h3 m-0")
                        with ui.element("div").classes("samples").props('role="group" aria-label="Sample scans"'):
                            for s in samples:
                                b = ui.element("button").classes("sample").props(
                                    f'type=button aria-pressed=false aria-label="Analyse sample: {pretty(s["true_label"])}, {s.get("plane", "")}"')
                                with b:
                                    html(f'<img src="/samples/{escape(s["filename"])}" alt="" loading="lazy">'
                                         f'<span class="n">{pretty(s["true_label"])}</span>'
                                         f'<span class="p">{escape(s.get("plane", "").capitalize())}</span>')
                                b.on("click", lambda s=s: pick_sample(s))
                                sample_buttons[s["filename"]] = b
                        html("Tumor scans come from Radiopaedia.org and were never seen in training. "
                             "No-tumor scans come from the dataset's test split.", tag="p").classes("t-tiny m-0")
            with ui.element("div").classes("readout min-w-0"):
                with ui.element("div").classes("controls"):
                    model_toggle = ui.toggle({k: m["name"] for k, m in inf.MODELS.items()}, value="densenet") \
                        .props('no-caps unelevated flat aria-label="Model"').classes("seg")
                    compare = ui.switch("Compare both").props("color=primary")
                status_box = ui.element("div")
                readout_box = ui.element("div").classes("flex flex-col gap-5")

        recent_box = ui.element("section").classes("section")

        with ui.element("section").classes("section"):
            heading("What do these classes mean?",
                    "The key difference is location: inside the brain, on its surface, or at its base.")
            items = "".join(
                f'<li><button type="button" data-c="{c}" aria-pressed="false">'
                f'<span class="where">{where}</span><span class="name">{name}</span><span class="desc">{text}</span></button></li>'
                for c, (name, where, text) in CLASS_INFO.items())
            html(f'<div class="anatomy"><ul>{items}</ul>{ANATOMY_SVG}</div>')

    # ---------- renderers ----------
    def render_status():
        statuses = {k: inf.status(k) for k in inf.MODELS}
        status_box.clear()
        with status_box:
            if "loading" in statuses.values():
                html('<span class="chip" role="status"><span class="dot-live"></span>Loading models…</span>')
            elif demo := [inf.MODELS[k]["name"] for k, s in statuses.items() if s == "demo"]:
                which = "real model" if len(demo) == len(statuses) else " and ".join(demo)
                html(f'<span class="chip warn" role="status"><span class="material-icons" aria-hidden="true">science</span>'
                     f'Demo mode: {which} not loaded</span>')
            else:
                html('<span class="chip ok" role="status"><span class="material-icons" aria-hidden="true">check_circle</span>'
                     'Models ready</span>')

    def render_viewer():
        viewer_box.clear()
        r = state["results"].get(state["view"])
        with viewer_box:
            if state["busy"] and state["preview"]:
                html(f'<div class="viewer single" aria-busy="true"><div class="cmp"><img src="{state["preview"]}" alt="Scan being analysed"></div>'
                     '<div class="scan"></div><div class="ticks"><i></i><i></i><i></i><i></i></div>'
                     '<span class="vlabel bl">Analysing…</span></div>')
            elif r:
                single = " single" if r["cam_url"] is None else ""
                cam = r["cam_url"] or r["orig_url"]
                html(f'<div class="viewer{single}"><div class="cmp">'
                     f'<img src="{r["orig_url"]}" alt="Original scan">'
                     f'<img class="top" src="{cam}" alt="Grad-CAM heatmap over the scan">'
                     '<div class="handle"></div><div class="knob"><span class="material-icons" aria-hidden="true">swap_horiz</span></div>'
                     '<input type="range" min="0" max="100" value="50" aria-label="Slide to compare Grad-CAM heatmap and original scan">'
                     '</div><div class="ticks"><i></i><i></i><i></i><i></i></div>'
                     + ('' if single else '<span class="vlabel tl">Grad-CAM</span><span class="vlabel tr">Original</span>')
                     + f'<span class="vlabel bl">{pretty(r["label"])} {pct(r["confidence"])}</span></div>')
                with ui.element("div").classes("flex flex-wrap items-center gap-3 mt-3"):
                    with ui.element("button").classes("btn btn-ghost").on("click", pick_file):
                        ui.icon("upload_file")
                        html("Analyse another scan", tag="span")
                    if len(state["results"]) > 1:
                        ui.toggle({k: f"Heatmap: {inf.MODELS[k]['name']}" for k in state["results"]}, value=state["view"],
                                  on_change=lambda e: (state.update(view=e.value), render_viewer())) \
                            .props("no-caps unelevated flat").classes("seg")
                s = state["sample"]
                if s:
                    src = escape(s.get("source", "unknown"))
                    link = f'<a href="{escape(s["source_url"])}" target="_blank" rel="noopener">{src}</a>' if s.get("source_url") else src
                    lic = f", {escape(s['license'])}" if s.get("license") else ""
                    html(f"Image: {link}{lic}", tag="p").classes("t-tiny m-0 mt-2")
            else:
                with ui.element("div").classes("viewer"):
                    html('<div class="ticks"><i></i><i></i><i></i><i></i></div>')
                    with ui.element("div").classes("drop").props(f"data-upload={upload.id}"):
                        ui.icon("center_focus_weak")
                        html("<strong>Drop a brain MRI here</strong><p>JPG or PNG, up to 10 MB. Processed in memory, never stored.</p>")
                        drop_btn = ui.element("button").classes("btn").props("type=button").on("click", pick_file)
                        with drop_btn:
                            ui.icon("upload_file")
                            html("Choose image", tag="span")
                        if not ready():
                            drop_btn.props("disabled")

    def render_readout():
        readout_box.clear()
        res = state["results"]
        with readout_box:
            if state["busy"]:
                html('<span class="chip" role="status"><span class="dot-live"></span>Analysing scan…</span>')
                return
            if not res:
                html("Pick a sample or drop a scan. The prediction, how sure the model is, and a heatmap of "
                     "where it looked appear here.", tag="p").classes("t-lead m-0")
                return
            true_label = state["sample"]["true_label"] if state["sample"] else None
            if len(res) == 1:
                (k, r), = res.items()
                demo = ' <span class="chip warn">Demo result</span>' if r["demo"] else ""
                html(f'<div class="flex flex-col gap-2"><span class="t-small">{inf.MODELS[k]["name"]} predicts</span>'
                     f'<div class="verdict">{pretty(r["label"])}</div>'
                     f'<span class="muted">{pct(r["confidence"])} confident, {r["inference_ms"]:.0f} ms on CPU</span>'
                     f'<div class="flex flex-wrap gap-2">{truth_chip(r, true_label)}{demo}</div></div>')
                html(triage_html(r))
                html(bars_html(r))
            else:
                cols = []
                for k, r in res.items():
                    demo = '<span class="chip warn">Demo</span>' if r["demo"] else ""
                    flag = ('<span class="chip warn"><span class="material-icons" aria-hidden="true">priority_high</span>Refer</span>'
                            if needs_referral(r) else "")
                    cols.append(f'<div class="flex flex-col gap-3"><span class="t-small">{inf.MODELS[k]["name"]}</span>'
                                f'<div class="verdict">{pretty(r["label"])}</div>'
                                f'<span class="muted">{pct(r["confidence"])}, {r["inference_ms"]:.0f} ms</span>'
                                f'<div class="flex flex-wrap gap-2">{truth_chip(r, true_label)}{flag}{demo}</div>'
                                f'{bars_html(r)}</div>')
                html(f'<div class="pair">{"".join(cols)}</div>')
                if any(needs_referral(r) for r in res.values()):
                    html(triage_html(next(r for r in res.values() if needs_referral(r))))

    def render_recent():
        items = app.storage.tab.get("recent", [])
        recent_box.clear()
        if not items:
            return
        with recent_box:
            html("Recent in this session", tag="h2").classes("t-h3 m-0")
            with ui.element("div").classes("recent"):
                for i, it in enumerate(items):
                    b = ui.element("button").props(f'type=button aria-label="Show again: {escape(it["label"])}"')
                    with b:
                        html(f'<img src="{it["thumb"]}" alt=""><span>{escape(it["label"])}</span>'
                             f'<span class="t-tiny">{it["conf"]}</span>')
                    b.on("click", lambda i=i: reopen(i))

    def render_all():
        render_viewer()
        render_readout()
        for fname, b in sample_buttons.items():
            b.props(f'aria-pressed={"true" if state["sample"] and state["sample"]["filename"] == fname else "false"}')
            b.props(remove="disabled") if ready() and not state["busy"] else b.props("disabled")

    # ---------- actions ----------
    def ready() -> bool:
        return "loading" not in {inf.status(k) for k in inf.MODELS}

    def pick_file():
        upload.run_method("pickFiles")

    async def analyse():
        if state["image"] is None or state["busy"] or not ready():
            return
        state["busy"] = True
        state["preview"] = data_url(state["image"], 640)
        keys = list(inf.MODELS) if compare.value else [model_toggle.value]
        render_all()
        ui.run_javascript(f"document.getElementById('{viewer_box.html_id}').scrollIntoView({{behavior: 'smooth', block: 'start'}})")
        try:
            results = {}
            for k in keys:
                r = await run.io_bound(inf.predict, state["image"], k)
                orig, overlay = await run.io_bound(inf.display_pair, state["image"], r["cam"])
                results[k] = {**r, "orig_url": data_url(orig), "cam_url": data_url(overlay) if overlay else None}
        except Exception:
            log.exception("prediction failed")
            ui.notify("This image could not be analysed. Try another scan.", type="negative")
            results = {}
        state.update(busy=False, results=results, view=keys[0])
        render_all()
        if results:
            first = results[keys[0]]
            recent = app.storage.tab.setdefault("recent", [])
            recent.insert(0, {"thumb": data_url(state["image"], 96, 70), "image": data_url(state["image"], 512, 90),
                              "label": pretty(first["label"]), "conf": pct(first["confidence"]), "sample": state["sample"]})
            del recent[RECENT_MAX:]
            render_recent()

    async def handle_upload(e):
        upload.reset()
        try:
            data = await e.file.read() if hasattr(e, "file") else e.content.read()
            image = inf.load_image(data)
        except ValueError:
            ui.notify("That file is not a JPG or PNG image. Choose a different file.", type="negative")
            return
        state.update(image=image, sample=None)
        await analyse()

    async def pick_sample(s: dict):
        try:
            image = inf.load_image((SAMPLES_DIR / s["filename"]).read_bytes())
        except (OSError, ValueError):
            ui.notify("This sample image could not be opened.", type="negative")
            return
        state.update(image=image, sample=s)
        await analyse()

    async def reopen(i: int):
        items = app.storage.tab.get("recent", [])
        if i >= len(items):
            return
        it = items[i]
        state.update(image=inf.load_image(base64.b64decode(it["image"].split(",", 1)[1])), sample=it.get("sample"))
        await analyse()

    async def on_compare():
        model_toggle.set_enabled(not compare.value)
        await analyse()

    upload.on_upload(handle_upload)
    upload.on_rejected(lambda: ui.notify("Choose a JPG or PNG under 10 MB.", type="warning"))
    model_toggle.on_value_change(analyse)
    compare.on_value_change(on_compare)

    def poll_status():
        render_status()
        if ready():
            render_all()
            timer.deactivate()

    render_status()
    render_all()
    render_readout()
    timer = ui.timer(0.5, poll_status)

    await ui.context.client.connected()
    if ui.context.client.has_socket_connection:  # client may be gone (closed tab, bots)
        render_recent()
