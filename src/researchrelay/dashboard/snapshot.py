"""Write one self-contained page. Host paths are shortened unless asked to keep them."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .model import run as views
from .model.graph import graph_view
from .page import render_page
from .server import finite

ABSOLUTE = re.compile(r"(?<![\w.~])/(?:[\w.+-]+/){2,}([\w.+-]+)")


def scrub(value: Any) -> Any:
    if isinstance(value, str):
        return ABSOLUTE.sub(lambda m: "…/" + m[1], value)
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    return value


def write_snapshot(target: Path, runs: list, profiles, keep_paths: bool = False) -> Path:
    data: dict[str, Any] = {"runs": [views.card(run, profiles) for run in runs], "detail": {}}
    for run in runs:
        summary = views.summary(run, profiles)
        data["detail"][run.name] = {
            "summary": summary,
            "timeline": views.timeline(run, profiles),
            "config": views.config_view(run, profiles),
            "paths": views.paths_view(run, {}),
            "usage": views.usage_view(run),
            "graph": graph_view(run),
            "experiments": {
                str(row["n"]): views.experiment_detail(run, profiles, row["n"])
                for row in summary["experiments"]
            },
        }
    data = json.loads(json.dumps(finite(data), ensure_ascii=False, allow_nan=False))
    target.mkdir(parents=True, exist_ok=True)
    page = target / "index.html"
    page.write_text(render_page(data if keep_paths else scrub(data)), "utf-8")
    return page
