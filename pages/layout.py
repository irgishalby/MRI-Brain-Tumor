"""Shared page frame: top bar, mobile tab bar, theme toggle, footer disclaimer."""
import json
from contextlib import contextmanager
from html import escape
from pathlib import Path

from nicegui import app, ui

ROOT = Path(__file__).resolve().parent.parent

NAV = [
    ("/", "Predict", "center_focus_strong"),
    ("/results", "Results", "insights"),
    ("/how-it-works", "How it works", "account_tree"),
    ("/about", "About", "info"),
]

DISCLAIMER = "Academic project. Not a medical device. Not for clinical diagnosis."

BRAND_MARK = """<svg viewBox="0 0 32 32" aria-hidden="true"><circle cx="16" cy="16" r="13" fill="none" stroke="currentColor" stroke-width="2.5"/>
<path d="M8 12h16M6 16h20M8 20h16" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>"""

ui.add_head_html("""
<meta name="theme-color" content="#F3F5F6">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<!-- non-blocking font load: a slow fonts CDN must not delay the app scripts -->
<link href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700&display=swap" rel="stylesheet"
      media="print" onload="this.media='all'">
<link rel="stylesheet" href="/static/app.css?v=6">
<script src="/static/app.js?v=6" defer></script>
""", shared=True)


def load_metrics() -> dict:
    """Re-read on every request so edited numbers show without a restart."""
    return json.loads((ROOT / "data" / "metrics.json").read_text(encoding="utf-8"))


def html(content: str, tag: str = "div"):
    """Trusted, app-authored markup only (never user input)."""
    return ui.html(content, sanitize=False, tag=tag)


@contextmanager
def frame(current: str):
    ui.colors(primary="#1D6B58", positive="#1D6B58", negative="#A8241C", warning="#8A4F06")
    dark = ui.dark_mode(None)  # follow the system until the visitor toggles

    async def toggle_dark():
        if dark.value is None:
            dark.value = not await ui.run_javascript("window.matchMedia('(prefers-color-scheme: dark)').matches")
        else:
            dark.value = not dark.value
        app.storage.tab["dark"] = dark.value

    links = "".join(
        f'<a href="{p}"{" aria-current=page" if p == current else ""}>{escape(label)}</a>' for p, label, _ in NAV)
    tabs = "".join(
        f'<a href="{p}"{" aria-current=page" if p == current else ""}>'
        f'<span class="material-icons" aria-hidden="true">{icon}</span>{escape(label)}</a>' for p, label, icon in NAV)

    with ui.element("header").classes("topbar w-full"):
        with ui.element("div").classes("topbar-inner"):
            html(f'<a class="brand" href="/">{BRAND_MARK}<span>Brain MRI Classifier</span></a>')
            html(f'<nav class="nav" aria-label="Main">{links}</nav>').classes("ml-auto")  # wrapper div: push nav right
            with ui.element("button").classes("icon-btn theme-btn").props('aria-label="Switch light or dark theme"') \
                    .on("click", toggle_dark):
                ui.icon("contrast")
    html(f'<nav class="tabbar" aria-label="Main">{tabs}</nav>')

    with ui.element("main").classes("page enter"):
        yield
        html(f"<p>{DISCLAIMER}</p>", tag="footer").classes("footer")

    async def restore_dark():
        await ui.context.client.connected()
        if ui.context.client.has_socket_connection and app.storage.tab.get("dark") is not None:
            dark.value = app.storage.tab["dark"]

    ui.timer(0, restore_dark, once=True)


def heading(title: str, lead: str | None = None, level: int = 2):
    with ui.element("div").classes("flex flex-col gap-2"):
        cls = "t-display" if level == 1 else "t-h2"
        html(escape(title), tag=f"h{level}").classes(f"{cls} m-0")
        if lead:
            html(escape(lead), tag="p").classes("t-lead m-0")


def todo(text: str):
    html(f"Not filled yet: {escape(text)}").classes("todo")


def pct(v: float) -> str:
    return f"{v:.1%}"
