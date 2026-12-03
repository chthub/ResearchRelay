"""Read stored run files without executing a run or importing its audit."""

from __future__ import annotations

import json
import re
import shlex
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path

from .requests import read_request


def read_json(path: Path, *, strict: bool = False) -> dict:
    try:
        value = json.loads(path.read_text("utf-8"))
        if isinstance(value, dict):
            return value
        if strict:
            raise ValueError(f"Expected a JSON object in {path}")
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        if strict:
            raise
    return {}


def read_jsonl(
    path: Path, *, strict: bool = False, warnings: list[dict] | None = None
) -> Iterator[tuple[int, dict]]:
    """Yield line numbers; strict readers tolerate only a truncated final line."""
    try:
        with path.open("rb") as stream:
            for line, raw in enumerate(stream, 1):
                if not raw.strip():
                    continue
                try:
                    value = json.loads(raw.decode("utf-8"))
                    if not isinstance(value, dict):
                        raise ValueError("Expected a JSON object")
                except ValueError as error:
                    if strict:
                        if raw.endswith(b"\n"):
                            raise ValueError(f"Malformed audit input {path}:{line}") from error
                        if warnings is not None:
                            warnings.append(
                                {
                                    "path": str(path),
                                    "line": line,
                                    "reason": "Truncated final JSONL record ignored",
                                }
                            )
                    continue
                yield line, value
    except FileNotFoundError:
        pass
    except OSError:
        if strict:
            raise


def experiment_number(source: str | Path | dict) -> int | None:
    if isinstance(source, dict):
        selected = source.get("selection") if "selection" in source else source.get("best")
        for number in (
            source.get("experiment"),
            source.get("number"),
            (source.get("latest") or {}).get("number"),
            (selected or {}).get("number"),
        ):
            if isinstance(number, int):
                return number
        source = str(source.get("candidate", ""))
    path = Path(source)
    for part in path.parts:
        if match := re.fullmatch(r"worker_reviewer(\d+)(?:-(?:worker|reviewer))?", part):
            return int(match[1])
    match = re.match(r"(\d+)-", path.name)
    return int(match[1]) if match else None


def continuation_source(path: Path, *, legacy: bool = False) -> Path | None:
    first, second = ("state.json", "result.json") if legacy else ("result.json", "state.json")
    state = read_json(path / first, strict=not legacy) or read_json(
        path / second, strict=not legacy
    )
    source = (state.get("continuation") or {}).get("source")
    if not source or not isinstance(source, str):
        return None
    source = Path(source)
    if legacy and (source / "run").is_dir():
        source /= "run"
    if (legacy or source.is_absolute()) and source.is_dir():
        return source.resolve()
    return None


def lineage_runs(path: Path, *, legacy: bool = False) -> list[Path]:
    """Follow continuation sources, newest source first, excluding the current run."""
    sources = []
    seen = {path.resolve()}
    while (source := continuation_source(path, legacy=legacy)) is not None and source not in seen:
        seen.add(source)
        sources.append(source)
        path = source
    return sources


def session_files(run: Path, directory: Path | None = None, pattern: str = "*.jsonl") -> list[Path]:
    """Locate native sessions under the run, or under a specific role's session directory."""
    root = run.resolve()
    paths = (
        directory.glob(pattern)
        if directory is not None
        else (root / "sessions").glob("*/" + pattern)
    )
    files = []
    for path in paths:
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError):
            continue
        if resolved.is_relative_to(root) and resolved.is_file():
            files.append(resolved)
    return list(dict.fromkeys(files))


def mount_snapshots(run: Path) -> list[dict]:
    snapshots = []
    for agent in sorted((run / "agents").glob("*")):
        role = read_json(agent / "host/role.json", strict=True).get("role", "unknown")
        path = agent / "host/paths.json"
        if path.exists():
            snapshots.append(
                {
                    "instance": agent.name,
                    "role": role,
                    "file": str(path),
                    "paths": read_json(path, strict=True).get("paths", []),
                }
            )
    return snapshots


def frozen_package(run: Path) -> Path | None:
    runtime = read_json(run / "runtime-config.json", strict=True)
    # A snapshot locates a referenced package, not necessarily the resume launcher.
    snapshot = runtime.get("snapshot")
    if snapshot:
        parent = Path(snapshot).parent
        if (parent / "runtime.template.json").is_file():
            return parent
    for snapshot in mount_snapshots(run):
        for mount in snapshot["paths"]:
            if not mount.get("source"):
                continue
            for parent in Path(mount["source"]).parents:
                if (parent / "runtime.template.json").is_file():
                    return parent
    return None


def frozen_task(run: Path) -> Path | None:
    for path in (run / "task.json", run.parent / "task.json"):
        if path.is_file():
            return path
    package = frozen_package(run)
    if package:
        path = package / "task/task.json"
        if path.is_file():
            return path
    return None


def _expected_bash_command(command: str) -> bool:
    # Find command boundaries outside quotes, escapes and comments. A single pipe
    # separates stages within one pipeline; the first stage is the one inspected.
    boundaries = r"""'[^']*'|"(?:\\.|[^"\\])*"|\\.|(?<!\S)#[^\n]*|(?P<end>[;\n()]|&&|\|\||\Z)"""
    start = 0
    for match in re.finditer(boundaries, command, re.DOTALL):
        if match.lastgroup != "end":
            continue
        lexer = shlex.shlex(command[start:match.start()], posix=True, punctuation_chars="|")
        start = match.end()
        lexer.whitespace_split = True
        try:
            words = list(lexer)
        except ValueError:
            return False
        while words:
            head = words[0]
            if head in {"if", "then", "elif", "else", "while", "until", "do", "!", "{"} or re.match(
                r"[A-Za-z_][A-Za-z0-9_]*=", head
            ):
                words = words[1:]
            elif (
                head == "timeout" and len(words) > 1
                and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?[smhd]?", words[1])
            ):
                words = words[2:]
            else:
                if head in {"diff", "cmp", "grep", "rg", "test", "["}:
                    return True
                break
    return False


def tool_outcome(event: dict, args: dict) -> str:
    if event.get("toolName") == "bash" and isinstance(command := args.get("command"), str):
        result = event.get("result") or {}
        code = (result.get("structuredContent") or {}).get("exit_code")
        if code is None and event.get("isError"):
            # Some Pi bash results carry the exit status only as a trailing status line.
            content = result.get("content") or []
            if content and content[-1].get("type") == "text":
                text = content[-1].get("text", "").rstrip()
                if text.rpartition("\n")[2] == "Command exited with code 1":
                    code = 1
        if type(code) is int and code == 1 and _expected_bash_command(command):
            return "expected_nonzero"
    return "error" if event.get("isError") else "success"


def trajectory_calls(
    agent: Path,
    role: str,
    request: dict,
    *,
    observe: Callable[[int, dict], None] | None = None,
    warnings: list[dict] | None = None,
) -> list[tuple[dict, int | None]]:
    """Pair each tool start and end once, scoped to one launch of a role instance."""
    path = agent / "logs/trajectory.jsonl"
    base = {
        "role": role,
        "instance": agent.name,
        "experiment": request.get("number"),
        "cwd": request.get("workspace"),
        "file": str(path),
    }
    launch = None
    calls: dict[tuple, tuple[dict, int | None]] = {}
    host_calls: dict[tuple, dict] = {}
    for line, event in read_jsonl(path, strict=True, warnings=warnings):
        if observe is not None:
            observe(line, event)
        kind = event.get("type")
        if kind == "role_launch":
            launch = event.get("instance_id")
        if kind == "entry_appended" and (entry := event.get("entry", {})).get(
            "customType"
        ) == "harness_tool_request":
            data = entry["data"]
            host_calls[launch, data["call_id"]] = data
        if kind not in {"tool_execution_start", "tool_execution_end"}:
            continue
        key = (launch, event.get("toolCallId"))
        start = kind == "tool_execution_start"
        call, end_line = calls.setdefault(
            key,
            (
                {
                    **base,
                    "line": line if start else None,
                    "launch": launch,
                    "tool": event.get("toolName", "unknown"),
                    "arguments": event.get("args", {}) if start else {},
                    "duration_seconds": None,
                },
                None,
            ),
        )
        if start or end_line is not None:
            continue
        outcome = tool_outcome(event, call["arguments"])
        duration = event.get("durationMs")
        call.update(
            duration_seconds=duration / 1000 if duration is not None else None,
            is_error=outcome == "error",
            expected_nonzero=outcome == "expected_nonzero",
        )
        if call["tool"] == "bash" and outcome == "success":
            ack = (event.get("result") or {}).get("structuredContent") or {}
            if ack.get("status") == "running" and isinstance(ack.get("job_id"), str):
                call["background_job_id"] = ack["job_id"]
        calls[key] = (call, line)
    for key, data in host_calls.items():
        if key in calls:
            call, _ = calls[key]
            call.update(host_backed=True, arguments=data["args"])
    return list(calls.values())


def tool_calls(run: Path) -> list[dict]:
    """Read recorded tool invocations (including codemode children) for an external audit."""
    calls = []
    for agent in sorted((run / "agents").glob("*")):
        role = read_json(agent / "host/role.json", strict=True).get("role", "unknown")
        request = read_request(agent / "host/request.jsonl")
        calls.extend(
            call for call, _ in trajectory_calls(agent, role, request) if call["line"] is not None
        )
    return calls


TOKEN_FIELDS = ("input", "output", "cacheRead", "cacheWrite", "reasoning", "totalTokens")
COST_FIELDS = ("input", "output", "cacheRead", "cacheWrite", "total")
NOTE = (
    "API-equivalent USD from Pi usage.cost, priced by runtime snapshot models[].cost "
    "(including tiers), not subscription-account billing; local GLM snapshot prices are 0. "
    "Cache hit rate = cacheRead / (input + cacheRead + cacheWrite), over measured requests. "
    "Reasoning is reported separately, not added again to output/cost. "
    "Missing usage/cost stays unknown. "
    "Scope: this run directory only; continuation source runs are not implicitly added."
)


class UsageCollector:
    """Prefer host completion events, then trajectory records bound to a call."""

    def __init__(self, run: Path, events: list[dict]):
        self.run = run
        self.calls: dict[tuple, dict] = {}
        self.current: dict[str, tuple] = {}
        self.catalogs: dict[str, dict] = {}
        self.prices: dict[tuple, dict] = {}
        for event in events:
            if event.get("type") == "model_request":
                data = event.get("data", {})
                self._call(
                    event["instance"],
                    event.get("role", "unknown"),
                    event.get("experiment"),
                    data,
                    "model_request_event",
                )
            elif event.get("type") == "model_usage":
                self._call(
                    event["instance"],
                    event.get("role", "unknown"),
                    event.get("experiment"),
                    {**event, "phase": "end"},
                    "model_usage_event",
                )

        self.current.clear()

    def _call(self, instance: str, role: str, experiment, data: dict, source: str) -> tuple:
        key = (data.get("instance_id", instance), data.get("call_id"))
        record = self.calls.setdefault(
            key,
            {
                "instance": instance,
                "role": role,
                "experiment": experiment,
                "call_id": data.get("call_id"),
                "usage": None,
            },
        )
        if data.get("phase") == "start":
            self.current[instance] = key
        if data.get("usage") is not None and (
            record.get("usage") is None or source.endswith("_event")
        ):
            record.update(
                provider=data.get("provider"),
                model=data.get("response_model") or data.get("model"),
                requested_model=data.get("model"),
                usage=data["usage"],
                cost=data.get("cost", data["usage"].get("cost")),
                source=source,
                prices=data.get("prices"),
                kind=data.get("kind", "agent"),
            )
        return key

    def observe(
        self, agent: Path, role: str, request: dict, event: dict, line: int | None = None
    ) -> dict | None:
        instance = agent.name
        experiment = request.get(
            "number", request.get("experiment", request.get("selection", {}).get("number"))
        )
        entry = event.get("entry", {})
        if entry.get("customType") == "research_model_call":
            key = self._call(instance, role, experiment, entry.get("data", {}), "trajectory_entry")
            return self.calls[key]
        if event.get("type") != "message_end":
            return None
        message = event.get("message", {})
        if message.get("role") != "assistant" or message.get("usage") is None:
            return None
        key = self.current.get(instance)
        if key is None:
            if line is None:
                return None
            # The dashboard passes a line number to display unbound messages.
            key = (instance, f"message_end:{line}")
        record = self.calls.setdefault(
            key,
            {
                "instance": instance,
                "role": role,
                "experiment": experiment,
                "call_id": key[1],
                "usage": None,
            },
        )
        if record.get("usage") is None:
            record.update(
                provider=message.get("provider"),
                model=message.get("model"),
                usage=message["usage"],
                cost=message["usage"].get("cost"),
                source="trajectory_message_end",
                kind="agent",
            )
        # No second message is attributed to this request.
        self.current.pop(instance, None)
        return None

    def _price(self, record: dict) -> None:
        instance = record["instance"]
        if instance not in self.catalogs:
            path = self.run / "agents" / instance / "pi-home/models.json"
            self.catalogs[instance] = read_json(path, strict=True)
        provider, model = record.get("provider"), record.get("model")
        if provider is None or model is None:
            role = read_json(self.run / "agents" / instance / "host/role.json", strict=True)
            provider, model = role.get("provider", "unknown"), role.get("model", "unknown")
            record.update(provider=provider, model=model)
        prices = record.get("prices")
        if prices is None:
            models = (
                self.catalogs[instance].get("providers", {}).get(provider, {}).get("models", [])
            )
            prices = next((m.get("cost") for m in models if m.get("id") == model), None)
        if prices is not None:
            self.prices[(provider, model)] = {
                "provider": provider,
                "model": model,
                "cost_per_million_tokens": prices,
                "source": "runtime_snapshot",
            }

    def report(self) -> dict:
        rows = list(self.calls.values())
        for row in rows:
            self._price(row)
        return {
            "note": NOTE,
            **summarize_usage(rows, usage_totals),
            "prices": list(self.prices.values()),
        }


def usage_totals(records: list[dict]) -> dict:
    measured = [r for r in records if r.get("usage") is not None]
    priced = [
        r
        for r in measured
        if isinstance(r.get("cost"), dict) and r["cost"].get("total") is not None
    ]
    tokens = {key: sum(r["usage"].get(key, 0) or 0 for r in measured) for key in TOKEN_FIELDS}
    denominator = sum(tokens[key] for key in ("input", "cacheRead", "cacheWrite"))
    return {
        "requests": len(records),
        "usage_requests": len(measured),
        "cost_requests": len(priced),
        "missing_usage_requests": len(records) - len(measured),
        "missing_cost_requests": len(records) - len(priced),
        "tokens": tokens,
        "cache_hit_numerator": tokens["cacheRead"],
        "cache_hit_denominator": denominator,
        "cache_hit_rate": tokens["cacheRead"] / denominator if denominator else None,
        "cost_usd": {key: sum(r["cost"].get(key, 0) or 0 for r in priced) for key in COST_FIELDS}
        if priced
        else None,
        "sources": dict(Counter(r.get("source", "missing") for r in records)),
    }


def summarize_usage(rows: list[dict], summarize: Callable[[list[dict]], dict]) -> dict:
    roles, experiments, models = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        roles[row["role"]].append(row)
        experiment = row.get("experiment")
        experiments[str(experiment) if experiment is not None else "unassigned"].append(row)
        models[f"{row.get('provider', 'unknown')}/{row.get('model', 'unknown')}"].append(row)
    return {
        "totals": summarize(rows),
        "by_role": {key: summarize(value) for key, value in sorted(roles.items())},
        "by_experiment": {key: summarize(value) for key, value in sorted(experiments.items())},
        "by_model": {key: summarize(value) for key, value in sorted(models.items())},
    }
