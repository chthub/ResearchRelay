"""GPU jobs of a run: the host record when it exists, the event log otherwise."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ACTIVE = {"queued", "running", "unknown"}
# Ended without a usable result; a cancelled job is counted on its own.
FAILED = {"failed", "timed_out", "lost"}
STATES = ACTIVE | FAILED | {"succeeded", "cancelled"}
PREFIX = "gpu_job_"


def _time(value) -> float | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _record(path: Path) -> dict:
    try:
        value = json.loads(path.read_text("utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _number(value) -> float | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def collect(paths: list[Path], trail: list[dict], *, closed: bool = False) -> list[dict]:
    """One row per job, oldest first. Only fields that are safe to show: no host paths."""
    jobs: dict[str, dict] = {}
    observed: dict[str, float] = {}
    cancel_errors: dict[str, str] = {}

    def row(identifier: str) -> dict:
        return jobs.setdefault(
            identifier,
            {
                "id": identifier,
                "experiment": None,
                "state": "queued",
                "submitted": None,
                "started": None,
                "ended": None,
                "gpus": None,
                "minutes": None,
                "exit_code": None,
                "message": None,
            },
        )

    for event in trail:
        kind = str(event.get("type") or "")
        identifier = event.get("job_id")
        if not kind.startswith(PREFIX) or not isinstance(identifier, str):
            continue
        state, at = kind[len(PREFIX) :], _time(event.get("timestamp"))
        job = row(identifier)
        if job["experiment"] is None:
            job["experiment"] = event.get("experiment")
        if job["submitted"] is None:
            job["submitted"] = at
        if state == "cancel_requested":
            cancel_errors.pop(identifier, None)
        if state == "cancel_failed" and isinstance(event.get("message"), str):
            cancel_errors[identifier] = event["message"]
        if state not in STATES:
            continue  # submitted, reattached, cancel_failed: the state is unchanged
        if closed and at is not None:
            observed[identifier] = at
        job.update(state=state, exit_code=event.get("exit_code"), message=event.get("message"))
        if state == "running":
            job["started"] = job["started"] or at
        elif state not in ACTIVE:
            job["ended"] = at
    # The record carries the scheduler's own start and end, which polling only approximates.
    # A continued run copies its source's records, so the last directory wins.
    for path in paths:
        for file in sorted((path / "gpu-jobs").glob("*/record.json")):
            record = _record(file)
            identifier = record.get("job_id")
            if not isinstance(identifier, str) or record.get("state") not in STATES:
                continue
            job = row(identifier)
            for key in ("experiment", "state", "gpus", "minutes", "exit_code", "message"):
                job[key] = record.get(key)
            for key in ("submitted", "started", "ended"):
                value = _number(record.get(key))
                if value is not None or key != "submitted":
                    job[key] = value
            if closed and record["state"] in ACTIVE:
                cancel_error = record.get("cancel_error")
                if isinstance(cancel_error, str):
                    cancel_errors[identifier] = cancel_error
                for transition in record.get("transitions") or []:
                    at = _number(transition.get("timestamp"))
                    if at is not None and transition.get("state") in ACTIVE:
                        observed[identifier] = max(at, observed.get(identifier, at))
    for identifier, job in jobs.items():
        if job["state"] in ACTIVE:
            job["ended"] = None
            if closed:
                job["state"] = "unknown"
                job["partial_until"] = max(
                    (at for at in (observed.get(identifier), job["started"], job["submitted"])
                     if at is not None),
                    default=None,
                )
                job["message"] = cancel_errors.get(identifier) or job["message"]
        if isinstance(job["message"], str):
            job["message"] = job["message"][:300]
    return sorted(jobs.values(), key=lambda job: (job["submitted"] or 0, job["id"]))


def view(jobs: list[dict], now: float) -> list[dict]:
    """Measure an active job up to now, or its last observation if the run closed."""
    rows = []
    for job in jobs:
        submitted, started = job["submitted"], job["started"]
        end = job["ended"] if job["state"] not in ACTIVE else job.get("partial_until", now)
        queued = run = None
        if submitted is not None:
            until = started if started is not None else end
            queued = max(0.0, until - submitted) if until is not None else None
        if started is not None and end is not None and job["state"] != "queued":
            run = max(0.0, end - started)
        rows.append({**job, "queued_s": queued, "run_s": run})
    return rows


def totals(rows: list[dict]) -> dict | None:
    """Run-level or experiment-level figures; None when there are no jobs."""
    if not rows:
        return None
    return {
        "jobs": len(rows),
        # GPU time: a job on two GPUs for a minute used two GPU-minutes.
        "gpu_s": sum((r["run_s"] or 0) * (r["gpus"] or 1) for r in rows),
        "queued_s": sum(r["queued_s"] or 0 for r in rows),
        "failed": sum(r["state"] in FAILED for r in rows),
        "cancelled": sum(r["state"] == "cancelled" for r in rows),
        "running": sum(r["state"] == "running" for r in rows),
        "queued": sum(
            r["state"] in {"queued", "unknown"} and "partial_until" not in r for r in rows
        ),
    }
