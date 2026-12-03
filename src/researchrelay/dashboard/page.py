"""Assemble the page: the listed files are inlined in order, for live and snapshot alike."""

from __future__ import annotations

import json
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
CSS = ["css/tokens.css", "css/base.css", "css/components.css"]
JS = [
    "js/core/strings.js",
    "js/core/format.js",
    "js/core/html.js",
    "js/core/morph.js",
    "js/core/api.js",
    "js/ui/widgets.js",
    "js/ui/gantt.js",
    "js/ui/chart.js",
    "js/ui/lineage.js",
    "js/views/runs.js",
    "js/views/overview.js",
    "js/views/experiments.js",
    "js/views/graph.js",
    "js/views/timeline.js",
    "js/views/sessions.js",
    "js/views/usage.js",
    "js/views/events.js",
    "js/views/config.js",
    "js/app.js",
]


def render_page(snapshot: dict | None = None) -> str:
    css = "\n".join((WEB / name).read_text("utf-8") for name in CSS)
    js = "\n".join((WEB / name).read_text("utf-8") for name in JS)
    data = ""
    if snapshot is not None:
        text = json.dumps(snapshot, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
        data = f'<script id="snapshot" type="application/json">{text}</script>'
    template = (WEB / "index.html").read_text("utf-8")
    return template.replace("/*CSS*/", css).replace("<!--DATA-->", data).replace("/*JS*/", js)
