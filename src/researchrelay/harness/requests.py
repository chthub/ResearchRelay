"""Append-only JSON Lines role requests."""

from __future__ import annotations

import json
from pathlib import Path

from .contracts import decode


def read_response(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Response must be a regular JSON file")
    limit = 1024 * 1024
    with path.open("rb") as stream:
        value = decode(stream.read(limit + 1), limit=limit)
    if not isinstance(value, dict) or not value:
        raise ValueError("Response must be a nonempty JSON object")
    return value


def request_records(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="\n") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_request(path: Path) -> dict:
    """Restore current context by applying successive top-level field updates."""
    current = {}
    for record in request_records(path):
        current.update(record)
    return current


# The experiment allowance is planning information for the planner, not host bookkeeping.
HOST_FIELDS = {
    "history",
    "attempt",
    "repair_round",
    "evaluation_stale",
    "question_path",
    "reply_path",
    "retries_exhausted",
    "budget",
    "model_calls",
    "max_model_calls",
    "deadline",
    "deadline_ms",
    "max_calls",
    "elapsed_seconds",
    "remaining_seconds",
}


def role_view(request: dict) -> dict:
    view = {key: value for key, value in request.items() if key not in HOST_FIELDS}
    for key in ("baseline", "selection"):
        if isinstance(view.get(key), dict):
            view[key] = role_view(view[key])
    if isinstance(view.get("completed_experiments"), list):
        view["completed_experiments"] = [role_view(item) for item in view["completed_experiments"]]
    # Task inputs and evaluator metrics are user data, not host bookkeeping.
    return view


def append_request(path: Path, request: dict, *, full: bool = False) -> tuple[dict, int, dict]:
    records = request_records(path)
    previous = {}
    for record in records:
        previous.update(record)
    # Full scientific history stays in host state for selection validation. Roles
    # receive completed_experiments and can inspect the shared evaluation/review files.
    delta = {
        key: value
        for key, value in role_view(request).items()
        if full
        or key not in previous
        or previous[key] != value
        or (
            request.get("mode") == "answer_question"
            and key in {"experiment", "instruction", "question"}
        )
        or key
        in {
            "mode",
            "remaining_candidates",
            "completed_experiments",
            "planner_mode",
            "running_experiments",
            "queued_experiments",
            "free_worker_slots",
            "remaining_wall_seconds",
            "remaining_model_calls",
            "available_model_calls",
        }
    }
    with path.open("a", encoding="utf-8", errors="replace") as stream:
        stream.write(json.dumps(delta, ensure_ascii=False, allow_nan=False) + "\n")
    return delta, len(records) + 1, inline_request(delta, request, {} if full else previous)


def inline_request(delta: dict, request: dict, previous: dict) -> dict:
    """Project the logged update onto what this turn needs to tell the role."""
    if request.get("mode") == "answer_question":
        return {key: request[key] for key in ("experiment", "question")}
    inline = dict(delta)
    if "number" in request:
        inline["number"] = request["number"]
    if request.get("evaluation_path") and any(
        key in inline for key in ("evaluation", "selection", "repair", "prior_findings")
    ):
        inline["evaluation_path"] = request["evaluation_path"]
    selection, earlier = inline.get("selection"), previous.get("selection")
    if isinstance(selection, dict) and isinstance(earlier, dict) and (
        "number" in selection and selection["number"] == earlier.get("number")
    ):
        inline["selection"] = {
            key: value for key, value in selection.items()
            if key == "number" or value != earlier.get(key)
        }
    # Membership conveys the status; assignments are already in the planner session.
    for key in ("running_experiments", "queued_experiments"):
        if key in inline:
            inline[key] = [item["number"] for item in inline[key]]
    return inline
