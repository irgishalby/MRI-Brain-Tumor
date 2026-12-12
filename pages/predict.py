"""Page 1 - Predict: 1-3 images of one patient (upload or example case) -> per-image results + combined result."""
import base64
import io
import itertools
import json
import logging
from html import escape

from nicegui import app, run, ui

import config
import inference as inf
from pages.layout import ROOT, frame, heading, html, pct

SAMPLES_DIR = ROOT / "samples"
log = logging.getLogger(__name__)
_batch_ids = itertools.count(1)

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

MODES = {"densenet": "DenseNet121", "cnn": "CNN Baseline", "both": "Compare both"}
COMBINE_NOTE = "Combining views is a simple app-level rule; the model itself analyzes one image at a time."
DETAIL_TIP = ("Detail mode: DenseNet heatmap from an earlier layer (14×14 instead of 7×7). Sharper and sometimes "
              "pinpoints the tumor, but more scattered on other images.")
LOW_RELIABILITY = ("⚠ Model attention is mostly outside the brain — this prediction may rely on image artifacts. "
                   "Low reliability.")


def pretty(cls: str) -> str:
    return CLASS_INFO.get(cls, (cls,))[0]


def filled(v) -> str:
    """Hide unfilled placeholders ("TODO ...") from visitors."""
    return "" if not v or str(v).upper().startswith("TODO") else str(v)


def load_samples() -> list[dict]:
    try:
        items = json.loads((SAMPLES_DIR / "samples.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [s for s in items if s.get("filename") and (SAMPLES_DIR / s["filename"]).is_file()]


def load_cases() -> list[dict]:
    """Samples grouped by case_id, in file order."""
    groups: dict[str, list] = {}
    for s in load_samples():
        groups.setdefault(s.get("case_id") or s["filename"], []).append(s)
    return [{"id": k, "images": v[:config.MAX_IMAGES], "true_label": v[0].get("true_label"),
             "name": filled(v[0].get("case_name")) or pretty(v[0].get("true_label")),
             "limitation": any(x.get("known_limitation") for x in v),
             "caption": next((filled(x.get("caption")) for x in v if filled(x.get("caption"))), "")}
            for k, v in groups.items()]


def data_url(img, size: int | None = None, quality: int = 88) -> str:
    if size:
        img = img.copy()
        img.thumbnail((size, size))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def combine(rs: list[dict]) -> dict:
    """Average the probability vectors of several images."""
    probs = {c: sum(r["probs"][c] for r in rs) / len(rs) for c in inf.CLASS_NAMES}
    label = max(probs, key=probs.get)
    return {"probs": probs, "label": label, "confidence": probs[label]}


def triage_reasons(rs: list[dict], combined: dict, nums: list[int]) -> list[str]:
    """`nums`: the image number shown on each result's card, so reasons point at the right card."""
    reasons = []
    hits = [str(n) for n, r in zip(nums, rs)
            if any(r["probs"][c] >= config.TUMOR_PROB_THRESHOLD for c in inf.TUMOR_CLASSES)]
    if hits:
        where = f" in image {', '.join(hits)}" if len(rs) > 1 else ""
        reasons.append(f"tumor probability at or above {config.TUMOR_PROB_THRESHOLD:.0%}{where}")
    if combined["confidence"] < config.MIN_CONFIDENCE:
        reasons.append(f"{'combined ' if len(rs) > 1 else ''}confidence under {config.MIN_CONFIDENCE:.0%}")
    return reasons


def bars_html(probs: dict, label: str) -> str:
    rows = []
    for cls in sorted(inf.CLASS_NAMES, key=lambda c: -probs[c]):
        p = probs[cls]
        top = " top" if cls == label else ""
        rows.append(f'<div class="bar-row{top}"><span>{pretty(cls)}</span>'
                    f'<div class="bar" role="img" aria-label="{pretty(cls)} {pct(p)}"><span style="--p:{p * 100:.1f}%"></span></div>'
                    f'<span class="v">{pct(p)}</span></div>')
    return f'<div class="bars">{"".join(rows)}</div>'


def icon(name: str) -> str:
    return f'<span class="material-icons" aria-hidden="true">{name}</span>'


def truth_chip(label: str, true_label: str | None) -> str:
    if not true_label:
        return ""
    if label == true_label:
        return f'<span class="chip ok">{icon("check")}Correct</span>'
    return f'<span class="chip bad">{icon("close")}Wrong, the label is {pretty(true_label).lower()}</span>'


def banner(text: str, kind: str = "", sub: str = "") -> str:
    ico = "check_circle" if kind == "clear" else "priority_high"
    sub = f'<br><span class="t-small" style="color:inherit;font-weight:500">{sub}</span>' if sub else ""
    return f'<div class="triage {kind}" role="status">{icon(ico)}<span>{text}{sub}</span></div>'


def credit_html(case: dict) -> str:
    parts = []
    for s in {(s.get("source"), s.get("source_url"), s.get("author"), s.get("license")): 0 for s in case["images"]}:
        src, url, author, lic = (escape(filled(v)) for v in s)
        src = f'<a href="{url}" target="_blank" rel="noopener">{src or "source"}</a>' if url else src
        parts.append(", ".join(x for x in (src, f"by {author}" if author else "", lic) if x))
    return f'<p class="credit">{"; ".join(parts)}</p>'


@ui.page("/")
async def predict_page():
    state = {"images": [], "mode": "densenet", "detail": False, "case": None, "batch": 0, "busy": False}
    cases = load_cases()
    case_names = {c["id"]: c["name"] for c in cases}
    case_buttons: dict[str, ui.element] = {}

    def keys() -> list[str]:
        return list(inf.MODELS) if state["mode"] == "both" else [state["mode"]]

    def rk(k: str) -> str:
        """Result cache key: model + Grad-CAM layer, so detail mode keeps both heatmaps."""
        return f"{k}/{inf.gradcam_layer(k, state['detail'])}"

    def active() -> list[tuple[int, dict]]:
        """(image number, image) for the images the visitor has selected."""
        return [(i + 1, img) for i, img in enumerate(state["images"]) if img["on"]]

    def ready() -> bool:
        return "loading" not in {inf.status(k) for k in inf.MODELS}

    with frame("/"):
        heading("Brain MRI tumor classifier", "AI-assisted brain MRI screening, an academic project", level=1)

        upload = ui.upload(multiple=True, auto_upload=True, max_files=config.MAX_IMAGES,
                           max_file_size=config.MAX_UPLOAD_MB * 1024 * 1024) \
            .props('accept=".jpg,.jpeg,.png,image/jpeg,image/png"').classes("hidden")

        with ui.element("section").classes("workstation"):
            with ui.element("div").classes("flex flex-col gap-6 min-w-0"):
                input_box = ui.element("div").classes("w-full")
                if cases:
                    with ui.element("div").classes("flex flex-col gap-3"):
                        html("Example cases where the model focuses on the tumor", tag="h2").classes("t-h3 m-0")
                        groups = [("", [c for c in cases if not c["limitation"]]),
                                  ("Known limitations", [c for c in cases if c["limitation"]])]
                        for title, group in groups:
                            if not group:
                                continue
                            if title:
                                html(f'<span class="chip warn">{icon("report")}{title}</span>'
                                     '<p class="t-tiny m-0 mt-1">Cases where the model fails or looks in the wrong place, shown on purpose.</p>')
                            with ui.element("div").classes("cases").props(f'role="group" aria-label="{title or "Example cases"}"'):
                                for c in group:
                                    with ui.element("div").classes("case-wrap"):
                                        first = c["images"][0]
                                        seq = filled(first.get("sequence"))
                                        n = len(c["images"])
                                        b = ui.element("button").classes("case").props(
                                            f'type=button aria-pressed=false aria-label="Analyse example case: {escape(c["name"])}, {n} images"')
                                        with b:
                                            thumbs = "".join(f'<img src="/samples/{escape(s["filename"])}" alt="" loading="lazy">'
                                                             for s in c["images"])
                                            html(f'<span class="thumbs n{n}">{thumbs}</span>'
                                                 f'<span class="n">{escape(c["name"])}</span>'
                                                 f'<span class="p">{pretty(c["true_label"])} · {n} view{"s" if n > 1 else ""}'
                                                 f'{" · " + escape(seq) if seq else ""}</span>')
                                        b.on("click", lambda c=c: pick_case(c))
                                        case_buttons[c["id"]] = b
                                        if c["limitation"] and c["caption"]:
                                            html(escape(c["caption"]), tag="p").classes("t-small m-0")
                                        html(credit_html(c))
            with ui.element("div").classes("readout min-w-0"):
                with ui.element("div").classes("controls"):
                    mode_toggle = ui.toggle(MODES, value="densenet") \
                        .props('no-caps unelevated flat aria-label="Model"').classes("seg")
                    detail_switch = ui.switch("Detail mode").props(f'color=primary aria-label="{DETAIL_TIP}"')
                    detail_switch.tooltip(DETAIL_TIP)
                status_box = ui.element("div")
                summary_box = ui.element("div").classes("flex flex-col gap-5")

        cards_box = ui.element("section").classes("cards scroll-mt-24")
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
                with ui.element("span").classes("chip").props('role="status"'):
                    ui.spinner(size="1em")
                    html("Loading model…", tag="span")
            elif demo := [inf.MODELS[k]["name"] for k, s in statuses.items() if s == "demo"]:
                which = "real model" if len(demo) == len(statuses) else " and ".join(demo)
                html(f'<span class="chip warn" role="status">{icon("science")}Demo mode — {which} not loaded</span>')
            else:
                html(f'<span class="chip ok" role="status">{icon("check_circle")}Ready</span>')

    def render_input():
        input_box.clear()
        imgs = state["images"]
        with input_box:
            if not imgs:
                with ui.element("div").classes("viewer wide"):
                    html('<div class="ticks"><i></i><i></i><i></i><i></i></div>')
                    with ui.element("div").classes("drop").props(f"data-upload={upload.id}"):
                        ui.icon("center_focus_weak")
                        html(f"<strong>Drop 1–{config.MAX_IMAGES} MRI images of the same patient</strong>"
                             f"<p>Axial, coronal or sagittal. JPG or PNG, up to {config.MAX_UPLOAD_MB} MB each. "
                             "Processed in memory, never stored.</p>")
                        btn = ui.element("button").classes("btn").props("type=button").on("click", pick_file)
                        with btn:
                            ui.icon("upload_file")
                            html("Choose images", tag="span")
                        if not ready():
                            btn.props("disabled")
                return
            if state["case"]:
                html(f'Example case: <b>{escape(case_names.get(state["case"], ""))}</b>', tag="p").classes("t-small m-0 mb-2")
            with ui.element("div").classes("slots").props(f"data-upload={upload.id}"):
                for i, img in enumerate(imgs):
                    with ui.element("div").classes("slot"):
                        pick = ui.element("button").classes("slot-pick").props(
                            f'type=button aria-pressed={"true" if img["on"] else "false"} '
                            f'aria-label="Image {i + 1}: {"included" if img["on"] else "not included"} in the result"')
                        with pick:
                            html(f'<img src="{img["thumb"]}" alt=""><span class="num-badge">{i + 1}</span>')
                        pick.on("click", lambda img=img: toggle(img))
                        with ui.element("div").classes("slot-bar"):
                            ui.select({"": "View?", **{v: v.capitalize() for v in config.VIEWS}}, value=img["view"] or "",
                                      on_change=lambda e, img=img: (img.update(view=e.value or None), render_cards())) \
                                .props(f'dense outlined options-dense aria-label="View of image {i + 1}"').classes("grow")
                            ui.button(icon="close", on_click=lambda img=img: remove(img)) \
                                .props(f'flat round dense aria-label="Remove image {i + 1}"')
                if len(imgs) < config.MAX_IMAGES:
                    add = ui.element("button").classes("slot add").props("type=button").on("click", pick_file)
                    with add:
                        ui.icon("add_photo_alternate")
                        html("Add another view", tag="span")
                    if not ready() or state["busy"]:
                        add.props("disabled")
            with ui.element("div").classes("flex items-center gap-3 mt-3"):
                with ui.element("button").classes("btn btn-ghost").props("type=button").on("click", clear):
                    ui.icon("restart_alt")
                    html("Start over", tag="span")
                hint = (" · tap an image to use only that view, tap others to add them"
                        if len(imgs) > 1 else "")
                html(f"{len(active())} of {len(imgs)} images in the result{hint}", tag="span").classes("t-small")

    def model_result(k: str):
        rs = [img["results"].get(rk(k)) for _, img in active()]
        return (rs, combine(rs)) if rs and all(rs) else (None, None)

    def render_summary():
        summary_box.clear()
        imgs = [img for _, img in active()]
        nums = [n for n, _ in active()]
        with summary_box:
            if not imgs:
                html("Pick an example case or drop up to three views of one patient. Each image gets a prediction, "
                     "a confidence score and a heatmap of where the model looked.", tag="p").classes("t-lead m-0")
                return
            done = [model_result(k) for k in keys()]
            if state["busy"] or not all(rs for rs, _ in done):
                n = sum(all(rk(k) in img["results"] for k in keys()) for img in imgs)
                with ui.element("span").classes("chip").props('role="status"'):
                    ui.spinner(size="1em")
                    html(f"Analysing image {min(n + 1, len(imgs))} of {len(imgs)}…", tag="span")
                return
            multi = len(imgs) > 1
            labels = {img.get("true_label") for img in imgs}
            true_label = labels.pop() if len(labels) == 1 else None
            title = f"Combined result · {len(imgs)} images" if multi else "Result"
            cols, flags, disagree = [], [], []
            for k, (rs, comb) in zip(keys(), done):
                name = inf.MODELS[k]["name"]
                reasons = triage_reasons(rs, comb, nums)
                if reasons:
                    flags.append((name, reasons))
                if multi and len({r["label"] for r in rs}) > 1:
                    disagree.append(name)
                demo = '<span class="chip warn">Demo result</span>' if any(r["demo"] for r in rs) else ""
                sub = f"average of {len(rs)} images" if multi else f"{rs[0]['inference_ms']:.0f} ms on CPU, incl. heatmap"
                cols.append(f'<div class="flex flex-col gap-3"><span class="t-small">{title} · {name}</span>'
                            f'<div class="verdict">{pretty(comb["label"])}</div>'
                            f'<span class="muted">{pct(comb["confidence"])} confident, {sub}</span>'
                            f'<div class="flex flex-wrap gap-2">{truth_chip(comb["label"], true_label)}{demo}</div>'
                            f'{bars_html(comb["probs"], comb["label"])}</div>')
            html(f'<div class="pair">{"".join(cols)}</div>' if len(cols) > 1 else cols[0])
            if flags:
                who = len(keys()) > 1
                sub = "; ".join(f"{n + ': ' if who else ''}{', '.join(r)}" for n, r in flags)
                html(banner("Priority referral to radiologist recommended", sub=f"Reason: {sub}."))
            else:
                html(banner("No priority flag: confident no-tumor result.", "clear"))
            if disagree:
                who = f" ({' and '.join(disagree)})" if len(keys()) > 1 else ""
                html(banner(f"Views disagree{who} — radiologist review recommended"))
            if multi:
                html(COMBINE_NOTE, tag="p").classes("t-tiny m-0")

    def render_cards():
        cards_box.clear()
        if not active():
            return
        with cards_box:
            html("Per-image results", tag="h2").classes("t-h3 m-0")
            with ui.element("div").classes("rcards"):
                for num, img in active():
                    i = num - 1
                    rs = {k: img["results"].get(rk(k)) for k in keys()}
                    view = f" · {img['view'].capitalize()}" if img["view"] else ""
                    head = f'<div class="rhead"><b>Image {i + 1}{view}</b>'
                    if not all(rs.values()):
                        html(f'<article class="rcard" aria-busy="true">{head}</div>'
                             '<div class="shots"><figure class="shot"><div class="ph scan"></div>'
                             '<figcaption>Analysing…</figcaption></figure></div></article>')
                        continue
                    first = next(iter(rs.values()))
                    shots = [(first["pre_url"], "Preprocessed (model input)")]
                    warn = []
                    for k, r in rs.items():
                        if not r["cam_url"]:
                            continue
                        name = f" · {inf.MODELS[k]['name']}" if len(rs) > 1 else ""
                        low = r["attention"] < config.RELIABILITY_THRESHOLD
                        att = f'<br><span class="{"att low" if low else "att"}">Attention inside brain: {pct(r["attention"])}</span>'
                        shots.append((r["cam_url"], f"Grad-CAM{name}{att}"))
                        if low:
                            warn.append(f'<p class="lowrel" role="note">{LOW_RELIABILITY}'
                                        f'{" (" + inf.MODELS[k]["name"] + ")" if len(rs) > 1 else ""}</p>')
                    figs = "".join(f'<figure class="shot"><img src="{u}" alt="Image {i + 1}"><figcaption>{c}</figcaption></figure>'
                                   for u, c in shots)
                    parts = []
                    for k, r in rs.items():
                        demo = '<span class="chip warn">Demo</span>' if r["demo"] else ""
                        parts.append(f'<div class="rmodel"><div class="flex flex-wrap items-baseline gap-x-3">'
                                     f'<span class="t-small">{inf.MODELS[k]["name"]}</span>'
                                     f'<b class="rverdict">{pretty(r["label"])}</b>'
                                     f'<span class="muted num">{pct(r["confidence"])} · {r["inference_ms"]:.0f} ms</span></div>'
                                     f'<div class="flex flex-wrap gap-2">{truth_chip(r["label"], img.get("true_label"))}{demo}</div>'
                                     f'{bars_html(r["probs"], r["label"])}</div>')
                    html(f'<article class="rcard">{head}</div><div class="shots n{len(shots)}">{figs}</div>{"".join(warn)}'
                         f'{"".join(parts)}</article>')

    def render_recent():
        items = app.storage.tab.get("recent", [])
        recent_box.clear()
        if not items:
            return
        with recent_box:
            html("Recent predictions in this session", tag="h2").classes("t-h3 m-0")
            with ui.element("div").classes("recent"):
                for i, it in enumerate(items):
                    b = ui.element("button").props(f'type=button aria-label="Show again: {escape(it["label"])}"')
                    with b:
                        html(f'<img src="{it["thumb"]}" alt=""><span>{escape(it["label"])}</span>'
                             f'<span class="t-tiny">{it["conf"]} · {len(it["images"])} img</span>')
                    b.on("click", lambda i=i: reopen(i))

    def render_all():
        render_input()
        render_summary()
        render_cards()
        for cid, b in case_buttons.items():
            b.props(f'aria-pressed={"true" if state["case"] == cid else "false"}')
            b.props(remove="disabled") if ready() and not state["busy"] else b.props("disabled")

    # ---------- actions ----------
    def new_image(pil, view=None, true_label=None) -> dict:
        return {"pil": pil, "view": view, "true_label": true_label, "thumb": data_url(pil, 320),
                "pre": None, "results": {}, "on": True}

    def pick_file():
        upload.run_method("pickFiles")

    async def analyse():
        """Fill every missing (image, model) result. Re-checks the list each step, so changes mid-run are picked up."""
        if state["busy"] or not ready():
            render_all()
            return
        state["busy"] = True
        render_all()
        try:
            while todo := next(((img, k) for img in state["images"] for k in keys() if rk(k) not in img["results"]), None):
                img, k = todo
                key, detail = rk(k), state["detail"]  # fixed now: the switch may flip while awaiting
                try:
                    if img["pre"] is None:
                        img["pre"] = await run.io_bound(inf.preprocess, img["pil"])
                    r = await run.io_bound(inf.predict, img["pil"], k, img["pre"], detail)
                except Exception:
                    log.exception("prediction failed")
                    ui.notify("One image could not be analysed and was removed. Try another scan.", type="negative")
                    if img in state["images"]:
                        state["images"].remove(img)
                    continue
                img["results"][key] = {**r, "pre_url": data_url(r["preprocessed"]),
                                     "cam_url": data_url(r["heatmap_overlay"]) if r["heatmap_overlay"] else None}
                render_summary()
                render_cards()
        finally:
            state["busy"] = False
        render_all()
        record_recent()

    def record_recent():
        rs, comb = model_result(keys()[0])
        if not rs:
            return
        recent = app.storage.tab.setdefault("recent", [])
        entry = {"batch": state["batch"], "case": state["case"], "thumb": state["images"][0]["thumb"],
                 "label": pretty(comb["label"]), "conf": pct(comb["confidence"]),
                 "images": [{"url": data_url(img["pil"], 512, 90), "view": img["view"], "true_label": img["true_label"]}
                            for img in state["images"]]}
        # same patient (more views, another model, reopened): move to the front instead of duplicating
        recent[:] = [entry] + [r for r in recent if r["batch"] != state["batch"]]
        del recent[config.RECENT_MAX:]
        render_recent()

    def start_batch(case_id=None):
        state.update(images=[], case=case_id, batch=next(_batch_ids))

    async def handle_upload(e):
        upload.reset()
        if not ready():
            ui.notify("The model is still loading. Try again in a few seconds.", type="warning")
            return
        if state["case"] or not state["images"]:
            start_batch()
        skipped = 0
        for f in e.files:
            if len(state["images"]) >= config.MAX_IMAGES:
                skipped += 1
                continue
            try:
                state["images"].append(new_image(inf.load_image(await f.read())))
            except ValueError:
                ui.notify(f"{f.name} is not a JPG or PNG image.", type="negative")
        if skipped:
            ui.notify(f"Up to {config.MAX_IMAGES} images per patient; {skipped} ignored.", type="warning")
        await analyse()
        ui.run_javascript(f"document.getElementById('{cards_box.html_id}').scrollIntoView({{behavior: 'smooth', block: 'start'}})")

    async def pick_case(c: dict):
        start_batch(c["id"])
        for s in c["images"]:
            try:
                pil = inf.load_image((SAMPLES_DIR / s["filename"]).read_bytes())
            except (OSError, ValueError):
                ui.notify("An example image could not be opened.", type="negative")
                continue
            state["images"].append(new_image(pil, s.get("view"), s.get("true_label")))
        await analyse()

    async def reopen(i: int):
        items = app.storage.tab.get("recent", [])
        if i >= len(items):
            return
        it = items[i]
        start_batch(it["case"])
        state["batch"] = it["batch"]
        for x in it["images"]:
            state["images"].append(new_image(inf.load_image(base64.b64decode(x["url"].split(",", 1)[1])),
                                             x["view"], x["true_label"]))
        await analyse()

    def toggle(img: dict):
        """All selected: tap = only this view. Otherwise tap adds/removes it; removing the last selects all again."""
        imgs = state["images"]
        if all(x["on"] for x in imgs) and len(imgs) > 1:
            for x in imgs:
                x["on"] = x is img
        else:
            img["on"] = not img["on"]
            if not any(x["on"] for x in imgs):
                for x in imgs:
                    x["on"] = True
        render_all()  # results for every image are already computed: no new model run

    def remove(img: dict):
        state["images"].remove(img)
        state["case"] = None  # a partial example case is no longer that case
        if not any(x["on"] for x in state["images"]):
            for x in state["images"]:
                x["on"] = True
        render_all()

    def clear():
        start_batch()
        render_all()

    async def on_mode(e):
        state["mode"] = e.value
        detail_switch.set_enabled(e.value != "cnn")  # detail layer exists for DenseNet only
        await analyse()

    async def on_detail(e):
        state["detail"] = e.value
        await analyse()

    upload.on_multi_upload(handle_upload)
    upload.on_rejected(lambda: ui.notify(f"Choose JPG or PNG images under {config.MAX_UPLOAD_MB} MB.", type="warning"))
    mode_toggle.on_value_change(on_mode)
    detail_switch.on_value_change(on_detail)

    def poll_status():
        render_status()
        if ready():
            render_all()
            timer.deactivate()

    render_status()
    render_all()
    timer = ui.timer(0.5, poll_status)

    await ui.context.client.connected()
    if ui.context.client.has_socket_connection:  # client may be gone (closed tab, bots)
        render_recent()
