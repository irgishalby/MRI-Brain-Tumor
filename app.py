"""Brain MRI Tumor Classifier - NiceGUI web app. Run: python app.py"""
import logging
import os
from pathlib import Path

from nicegui import app, ui

import inference
import pages.about  # noqa: F401  (importing registers the routes)
import pages.how  # noqa: F401
import pages.predict  # noqa: F401
import pages.results  # noqa: F401

logging.basicConfig(level=logging.INFO)
ROOT = Path(__file__).resolve().parent

app.add_static_files("/samples", ROOT / "samples")
app.add_static_files("/assets", ROOT / "assets")
app.add_static_files("/static", ROOT / "static")
app.add_static_files("/notebook", ROOT / "notebook")
app.on_startup(inference.start_loading)

ui.run(
    host="0.0.0.0",
    port=int(os.getenv("PORT", "7860")),
    title="Brain MRI Tumor Classifier",
    favicon="🧠",
    dark=None,
    reconnect_timeout=30,  # phones drop the socket when switching apps; keep the result instead of reloading
    reload=False,
    show=False,
)
