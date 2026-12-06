"""Write UTC lifecycle events and summarize recorded timings."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock

from .cancellation import ExperimentCancelled

_LOCK = RLock()
_LOG = logging.getLogger(__name__)


def emit(run_dir: Path, event_type: str, **fields) -> None:
    """Append one complete record, serialized across role/evaluator threads."""
    try:
        with _LOCK:
            record = {
                "phase": event_type,
                **fields,
                "type": event_type,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            with (run_dir / "events.jsonl").open("a", encoding="utf-8", errors="replace") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    except Exception:
        _LOG.exception("Could not append harness event %s; execution continues", event_type)


@contextmanager
def span(run_dir: Path, stage: str, **fields) -> Iterator[dict]:
    """Emit paired boundaries, including failure; callers may add end-only fields."""
    end: dict = {}
    emit(run_dir, stage + "_start", **fields)
    try:
        yield end
    except ExperimentCancelled:
        end["status"] = "cancelled"
        raise
    except BaseException as error:
        end.update(status="error", error_type=type(error).__name__)
        raise
    finally:
        emit(run_dir, stage + "_end", **{**fields, "status": "ok", **end})


def seconds(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def intervals_summary(intervals: list[tuple[float, float]]) -> dict:
    merged: list[list[float]] = []
    points = []
    for start, end in sorted(intervals):
        if end < start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
        if end > start:
            points.extend([(start, 1), (end, -1)])
    active = peak = 0
    for _, delta in sorted(points):  # Ends precede starts at a shared boundary.
        active += delta
        peak = max(peak, active)
    return {
        "instance_seconds": sum(b - a for a, b in intervals if b >= a),
        "union_wall_seconds": sum(b - a for a, b in merged),
        "peak_concurrency": peak,
        "intervals": len(intervals),
    }


def event_intervals(events: list[dict]) -> tuple[dict, list[dict]]:
    starts: dict[tuple, list[dict]] = defaultdict(list)
    intervals: dict[str, list] = defaultdict(list)
    executions = []
    for e in events:
        kind = e.get("type", "")
        if not e.get("timestamp") or not kind.endswith(("_start", "_end")):
            continue
        stage, boundary = kind.rsplit("_", 1)
        phase = e.get("phase") if e.get("phase") in {"development", "delivery"} else None
        key = (stage, e.get("experiment"), e.get("attempt"), phase)
        if boundary == "start":
            starts[key].append(e)
        elif starts[key]:
            start = starts[key].pop(0)
            a, b = seconds(start["timestamp"]), seconds(e["timestamp"])
            intervals[stage].append((a, b))
            if stage in {"generation", "scoring"}:
                executions.append(
                    {
                        **e,
                        "stage": stage,
                        "seconds": b - a,
                        "source": "event_timestamp",
                        "start": a,
                        "end": b,
                    }
                )
    return intervals, executions
