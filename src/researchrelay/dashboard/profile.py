"""Optional per-task display settings from JSON. The default view needs none of this."""

from __future__ import annotations

import fnmatch
import json
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "score": {"label": None, "path": None},
    "baseline_path": None,
    "target": None,
    "stall_after_s": 900,
    "columns": [],
    "notes": [],
    "references": [],
    "engineering_only": False,
}


def lookup(value: Any, path: str | None) -> Any:
    for key in (path or "").split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _applies(item: dict, task: str) -> bool:
    patterns = item.get("tasks")
    return not patterns or any(fnmatch.fnmatch(task, pattern) for pattern in patterns)


def _read(path: Path) -> dict:
    try:
        value = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _reference(item: dict, directory: Path) -> dict:
    """`file` may list places to try, because a worktree and a checkout sit differently."""
    files = item.get("file") or []
    for name in [files] if isinstance(files, str) else files:
        shown = lookup(_read(directory / name), item.get("path"))
        if shown is not None:
            return {"label": item.get("label"), "value": shown}
    return {"label": item.get("label"), "value": None, "error": "reference file not readable"}


class Profiles:
    def __init__(self, files: list[Path] | None = None) -> None:
        self.loaded = [(path.resolve().parent, _read(path)) for path in files or []]

    def for_run(self, run, task: str) -> dict:
        """A file inside the run wins; then the first --profile matching the task."""
        for directory in (run.path, run.metadata_root):
            local = _read(directory / "dashboard.json")
            if local:
                return self._resolve(local, directory, task)
        for directory, value in self.loaded:
            if value and _applies(value, task):
                return self._resolve(value, directory, task)
        return dict(DEFAULTS)

    @staticmethod
    def _resolve(value: dict, directory: Path, task: str) -> dict:
        merged = {**DEFAULTS, **{k: v for k, v in value.items() if k != "tasks"}}
        merged["columns"] = [c for c in merged["columns"] if _applies(c, task)]
        merged["notes"] = [n for n in merged["notes"] if _applies(n, task)]
        merged["references"] = [
            _reference(item, directory) for item in merged["references"] if _applies(item, task)
        ]
        return merged
