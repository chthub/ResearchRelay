"""Best-effort UTC lifecycle events; never a prerequisite for execution."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock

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
    except BaseException as error:
        end.update(status="error", error_type=type(error).__name__)
        raise
    finally:
        emit(run_dir, stage + "_end", **{**fields, "status": "ok", **end})
