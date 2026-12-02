"""Read-only generic event, timing and usage views; never run audit plugins/providers."""

from __future__ import annotations

import json
import re
import threading
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from ...harness.plugins.generic import _event_intervals, intervals_summary
from ...harness.plugins.usage import UsageCollector, summarize_usage, usage_totals

STAGES = (
    "planning",
    "worker",
    "generation",
    "scoring",
    "review",
    "assumption",
    "delivery",
    "final_review",
)


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text("utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def records(path: Path):
    try:
        with path.open("rb") as stream:
            for line, raw in enumerate(stream, 1):
                try:
                    value = json.loads(raw.decode("utf-8"))
                except ValueError:
                    continue
                if isinstance(value, dict):
                    yield line, value
    except OSError:
        pass


def role_request_path(base: Path) -> Path:
    """Locate saved request evidence for the dashboard, including earlier layouts."""
    for name in ("host/request.jsonl", "host/request.json", "evidence/request.json"):
        path = base / name
        if path.is_file():
            return path
    return base / "host/request.jsonl"


def role_request(base: Path, path: Path | None = None, cache: dict | None = None) -> dict:
    path = path or role_request_path(base)
    if path.suffix != ".jsonl":
        return read_json(path)
    try:
        stat = path.stat()
    except OSError:
        return read_json(base / "host/context.json")
    key = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    cached = cache.get(path) if cache is not None else None
    if not cached or cached[0] != key:
        current = {}
        for _, record in records(path):
            current.update(record)
        cached = (key, current)
        if cache is not None:
            cache[path] = cached
    return {**cached[1], **read_json(base / "host/context.json")}


def timestamp(value) -> float | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (ValueError, AttributeError, TypeError):
        return None


class EventLog:
    """Keep complete records on the host; return small pages and lazy details to clients."""

    def __init__(self, path: Path):
        self.path = path
        self.rows: list[dict] = []
        self.offset = 0
        self.identity = None
        self.lock = threading.RLock()

    def update(self) -> list[dict]:
        with self.lock:
            try:
                stat = self.path.stat()
            except OSError:
                self.rows, self.offset, self.identity = [], 0, None
                return self.rows
            identity = (stat.st_dev, stat.st_ino)
            if identity != self.identity or stat.st_size < self.offset:
                self.rows, self.offset = [], 0
            self.identity = identity
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                while stream.tell() < stat.st_size:
                    raw = stream.readline(stat.st_size - stream.tell())
                    if not raw.endswith(b"\n"):
                        break  # A live writer may still be appending the final record.
                    self.offset = stream.tell()
                    try:
                        value = json.loads(raw)
                    except ValueError:
                        continue
                    if isinstance(value, dict):
                        self.rows.append(value)
            return self.rows

    @staticmethod
    def kind(event: dict) -> str:
        return event.get("type") or event.get("phase") or "unknown"

    def page(
        self, before: int | None = None, limit: int = 100, hide: set[str] | None = None
    ) -> dict:
        """Newest-last page of records; `hide` drops kinds without changing sequence numbers."""
        with self.lock:
            rows = self.update()
            end = len(rows) if before is None else min(len(rows), max(0, before - 1))
            size = max(1, min(limit, 300))
            picked: list[int] = []
            index = end - 1
            while index >= 0 and len(picked) < size:
                if not hide or self.kind(rows[index]) not in hide:
                    picked.append(index)
                index -= 1
            more = any(not hide or self.kind(r) not in hide for r in rows[: index + 1])
            result = []
            for index in reversed(picked):
                event = rows[index]
                kind = self.kind(event)
                selected = (
                    event.get("selection") if "selection" in event else event.get("best")
                ) or {}
                number = event.get("experiment", (event.get("latest") or selected).get("number"))
                if number is None:
                    candidate = Path(str(event.get("candidate", "")))
                    match = next(
                        (
                            re.fullmatch(r"worker_reviewer(\d+)", p)
                            for p in candidate.parts
                            if re.fullmatch(r"worker_reviewer(\d+)", p)
                        ),
                        None,
                    )
                    match = match or re.match(r"(\d+)-", candidate.name)
                    number = int(match[1]) if match else None
                result.append(
                    {
                        "seq": index + 1,
                        "kind": kind,
                        "phase": event.get("phase"),
                        "timestamp": event.get("timestamp"),
                        "role": event.get("role"),
                        "instance": event.get("instance"),
                        "number": number,
                        "status": event.get("status"),
                        "error_type": event.get("error_type"),
                        "error": str(event["error"])[:240] if event.get("error") else None,
                    }
                )
            kinds: dict[str, int] = {}
            for event in rows:
                kind = self.kind(event)
                kinds[kind] = kinds.get(kind, 0) + 1
            return {
                "events": result,
                "total": len(rows),
                "kinds": kinds,
                "next_before": result[0]["seq"] if result and more else None,
            }

    def detail(self, seq: int) -> dict:
        with self.lock:
            rows = self.update()
            if not 1 <= seq <= len(rows):
                raise IndexError("unknown event")
            return {"seq": seq, "event": rows[seq - 1]}


def timing(trail: list[dict], cache: dict) -> dict:
    # Only boundaries contribute to the audit's pure lifecycle parser.
    valid = []
    grouped: dict[int, list[dict]] = defaultdict(list)
    experiments = set()
    for event in trail:
        number = event.get("experiment")
        if type(number) is int:
            experiments.add(number)
        latest = (event.get("latest") or {}).get("number")
        if type(latest) is int:
            experiments.add(latest)
        experiments.update(n for n in event.get("experiments") or [] if type(n) is int)
        if event.get("type", "").endswith(("_start", "_end")) and timestamp(
            event.get("timestamp")
        ) is not None:
            valid.append(event)
            if number is not None:
                grouped[number].append(event)
    intervals, _ = _event_intervals(valid)
    timeline = []
    by_experiment = {}
    updated = {}
    for number in sorted(experiments):
        boundaries = grouped[number]
        cached = cache.get(number)
        if cached is None or cached[0] != boundaries:
            spans, _ = _event_intervals(boundaries)
            totals = {s: intervals_summary(spans[s]) if spans.get(s) else None for s in STAGES}
            rows = [
                {"experiment": number, "stage": stage, "start": start, "end": end}
                for stage in STAGES
                for start, end in spans.get(stage, [])
            ]
            cached = (boundaries, totals, rows)
        updated[number] = cached
        by_experiment[str(number)] = cached[1]
        timeline.extend(cached[2])
    cache.clear()
    cache.update(updated)
    return {
        "source": "event_timestamp" if intervals else "unknown",
        "stages": {
            s: intervals_summary(intervals[s]) if intervals.get(s) else None for s in STAGES
        },
        "by_experiment": by_experiment,
        "timeline": timeline,
    }


def usage_records(run: Path, trail: list[dict]) -> list[dict]:
    collector = UsageCollector(run, trail)
    outcomes = {}

    def outcome(instance, data):
        key = (data.get("instance_id", instance), data.get("call_id"))
        if data.get("phase") == "end":
            outcomes[key] = data.get("outcome", "unknown")

    for event in trail:
        if event.get("type") == "model_request":
            outcome(event.get("instance"), event.get("data", {}))
    typed_outcomes = dict(outcomes)
    for agent in sorted((run / "agents").glob("*")):
        role = read_json(agent / "host/role.json")
        request_path = role_request_path(agent)
        request = role_request(agent, request_path)
        if request_path.suffix != ".jsonl":
            request.update(read_json(agent / "host/context.json"))
        current = None
        for line, event in records(agent / "logs/trajectory.jsonl"):
            entry = event.get("entry", {})
            if entry.get("customType") == "research_model_call":
                data = entry.get("data", {})
                current = (data.get("instance_id", agent.name), data.get("call_id"))
                outcome(agent.name, data)
            if (
                event.get("type") == "message_end"
                and event.get("message", {}).get("role") == "assistant"
            ):
                key = current or (agent.name, f"message_end:{line}")
                message = event["message"]
                outcomes.setdefault(
                    key,
                    "error"
                    if message.get("errorMessage")
                    or message.get("stopReason") in {"error", "aborted"}
                    else "success",
                )
                current = None
            collector.observe(agent, role.get("role", "unknown"), request, event, line)
        # Assign missing provider/model from host metadata, never open pi-home models/auth.
        for record in collector.calls.values():
            if record["instance"] == agent.name:
                record["provider"] = record.get("provider") or role.get("provider", "unknown")
                record["model"] = record.get("model") or role.get("model", "unknown")
    return [
        {**record, "outcome": typed_outcomes.get(key, outcomes.get(key)), "run": str(run)}
        for key, record in collector.calls.items()
    ]


def usage_summary(rows: list[dict]) -> dict:
    result = usage_totals(rows)
    result.update(
        success=sum(r.get("outcome") == "success" for r in rows),
        failed=sum(r.get("outcome") not in {None, "success", "unknown"} for r in rows),
        unfinished_requests=sum(r.get("outcome") is None for r in rows),
        unknown_outcomes=sum(r.get("outcome") == "unknown" for r in rows),
    )
    if not result["usage_requests"]:
        result.update(tokens=None, cache_hit_numerator=None, cache_hit_denominator=None)
    return result


def usage_report(rows: list[dict], runs: list[Path]) -> dict:
    return {"runs": [str(p) for p in runs], **summarize_usage(rows, usage_summary)}


class HarnessRecords:
    """Events are cheap and always current; usage reads every trajectory, so it is on demand."""

    def __init__(self, path: Path):
        self.path = path
        self.events = EventLog(path / "events.jsonl")
        self.sources: dict[Path, HarnessRecords] = {}
        self.fingerprint = None
        self.cached_usage: list[dict] = []
        self.lock = threading.RLock()

    def _usage_rows(self) -> list[dict]:
        trail = self.events.update()
        paths = [
            self.path / "events.jsonl",
            *sorted((self.path / "agents").glob("*/logs/trajectory.jsonl")),
            *sorted((self.path / "agents").glob("*/host/*.json")),
            *sorted((self.path / "agents").glob("*/host/request.jsonl")),
        ]
        signature = []
        for path in paths:
            try:
                stat = path.stat()
                signature.append((str(path), stat.st_mtime_ns, stat.st_size))
            except OSError:
                pass
        if signature != self.fingerprint:
            self.cached_usage = usage_records(self.path, trail)
            self.fingerprint = signature
        return self.cached_usage

    def usage(self, sources: list[Path]) -> dict:
        with self.lock:
            rows = self._usage_rows()
            combined = list(rows)
            for path in sources:
                source = self.sources.setdefault(path, HarnessRecords(path))
                combined.extend(source._usage_rows())
            return {
                "current": usage_report(rows, [self.path]),
                "including_sources": usage_report(combined, [self.path, *sources]),
            }
