"""Find runs and keep per-run caches. Every file access here is a read."""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path

from ..harness.runfiles import lineage_runs, read_jsonl
from .model import facts as run_facts
from .model.records import EventLog, HarnessRecords, timestamp
from .model.sessions import SessionFile

USAGE_REFRESH_S = 30


RUN_FILES = ("state.json", "task-view.json", "runtime-config.json")


def resolve_run(path: Path) -> Path:
    nested = path / "run"
    return nested if any((nested / name).exists() for name in RUN_FILES) else path


def is_run(path: Path) -> bool:
    found = resolve_run(path)
    return any((found / name).exists() for name in RUN_FILES)


class Run:
    def __init__(self, name: str, path: Path, job: str | None) -> None:
        self.name, self.path, self.job = name, path, job
        self.metadata_root = path.parent if path.name == "run" else path
        self.role_root = path / "agents"
        self.records = HarnessRecords(path)
        self.sessions: dict[Path, SessionFile] = {}
        self.lock = threading.RLock()
        self._facts: tuple[str, dict] | None = None
        self._trails: dict[tuple[Run, ...], tuple[str, list[dict]]] = {}
        self.timing_cache: dict = {}
        self.request_cache: dict = {}
        self._usage: tuple[float, dict] | None = None
        self.card: tuple[str, dict] | None = None
        self.segments: tuple[Run, ...] = ()
        self.single_segment = False
        self.events = ChainEvents(self)

    def session(self, path: Path) -> SessionFile:
        with self.lock:
            handle = self.sessions.get(path)
            if handle is None:
                handle = self.sessions[path] = SessionFile(path)
        handle.update()
        return handle

    def session_files(self, inst: str) -> list[Path]:
        return run_facts.session_files(self, inst)

    def rev(self) -> str:
        """Changes whenever the recorded state or event log changes; costs two stats."""
        if self.segments:
            return "|".join(f"{part.name}:{part.rev()}" for part in self.segments)
        parts = []
        for name in ("state.json", "events.jsonl", "result.json"):
            try:
                stat = (self.path / name).stat()
                parts.append(f"{stat.st_mtime_ns:x}.{stat.st_size:x}")
            except OSError:
                parts.append("-")
        return "-".join(parts)

    def started(self) -> float:
        for _, event in read_jsonl(self.path / "events.jsonl"):
            at = timestamp(event.get("timestamp"))
            if at is not None:
                return at
        return run_facts.stamp(self.path / "run-plan.md") or run_facts.stamp(self.path)

    def trail(self, parts: tuple[Run, ...] | None = None) -> list[dict]:
        if not self.segments:
            return self.records.events.update()
        with self.lock:
            parts = self.segments if parts is None else parts
            rev = "|".join(part.rev() for part in parts)
            cached = self._trails.get(parts)
            if cached is None or cached[0] != rev:
                cached = self._trails[parts] = rev, sorted(
                    (event for part in parts for event in part.records.events.update()),
                    key=lambda event: timestamp(event.get("timestamp")) or 0,
                )
            return cached[1]

    def etag(self) -> str:
        """A stuck run writes nothing, yet its page must still turn to 'may be stuck'."""
        rev = self.rev()
        return rev if (self.path / "result.json").exists() else f"{rev}:{int(time.time() // 30)}"

    def facts(self) -> dict:
        with self.lock:
            rev = self.rev()
            cached = self._facts
            if cached and cached[0] == rev:
                return cached[1]
            value = run_facts.collect(self)
            self._facts = (rev, value)
            return value

    def usage(self) -> dict:
        """Reads every trajectory, so it is only computed on request and throttled."""
        with self.lock:
            if self._usage and time.time() - self._usage[0] < USAGE_REFRESH_S:
                return self._usage[1]
            value = self.records.usage(run_facts.source_runs(self))
            self._usage = (time.time(), value)
            return value


class ChainEvents(EventLog):
    """Reuse event paging and detail lookup over the logical run's ordered records."""

    def __init__(self, run: Run) -> None:
        super().__init__(run.path / "events.jsonl")
        self.run = run

    def update(self) -> list[dict]:
        self.rows = self.run.trail()
        return self.rows


def duplicate_run_name(name: str, paths: list[Path]) -> str:
    return f"Duplicate dashboard run name {name!r}: {', '.join(map(str, paths))}"


class Registry:
    def __init__(self, runs_dirs: list[Path], extra: list[Path]) -> None:
        self.runs_dirs, self.extra = runs_dirs, extra
        self.jobs: dict[str, str] = {}
        self.runs: dict[Path, Run] = {}
        self.segments: dict[Path, Run] = {}
        self.lock = threading.Lock()
        self.scanned = 0.0

    def scan(self) -> list[Run]:
        with self.lock:
            if time.time() - self.scanned < 5 and self.runs:
                return list(self.runs.values())
            candidates = [c for d in self.runs_dirs for c in sorted(d.glob("*")) if c.is_dir()]
            found: dict[Path, Run] = {}

            def add(path: Path) -> Run:
                path = resolve_run(path).resolve()
                name = path.parent.name if path.name == "run" else path.name
                match = re.search(r"-(\d{5,})$", name)
                job = self.jobs.get(name) or (match[1] if match else None)
                run = found.get(path) or self.segments.get(path)
                if run is None:
                    run = Run(name, path, job)
                run.single_segment = True
                run.job = job
                found[path] = run
                return run

            for child in [*candidates, *self.extra]:
                if not is_run(child):
                    continue
                run = add(child)
                for path in lineage_runs(run.path, legacy=True):
                    if path not in found:
                        add(path)
            groups: dict[Path, list[Run]] = {}
            for path, run in found.items():
                sources = lineage_runs(path, legacy=True)
                groups.setdefault(sources[-1] if sources else path, []).append(run)
            logical = {}
            for root, members in groups.items():
                name = found[root].name
                if len(members) == 1:
                    logical[root] = members[0]
                    continue
                members.sort(key=lambda part: (part.started(), part.name))
                latest = members[-1]
                run = self.runs.get(root)
                if run is None or run.path != latest.path or not run.segments:
                    run = Run(name, latest.path, latest.job)
                if run.segments != tuple(members):
                    run._facts = run._usage = run.card = None
                    run._trails.clear()
                run.segments = tuple(members)
                run.job = latest.job
                logical[root] = run
            self.segments = found
            self.runs = logical
            self.scanned = time.time()
            return list(self.runs.values())

    def get(self, name: str, *, segment: bool = False) -> Run | None:
        runs = self.scan()
        segments = [
            part for run in runs for part in run.segments or (run,) if part.name == name
        ]
        if len(segments) > 1:
            raise ValueError(duplicate_run_name(name, [run.path for run in segments]))
        if not segment:
            logical = next((run for run in runs if run.name == name), None)
            if logical is not None:
                return logical
        return segments[0] if segments else None
