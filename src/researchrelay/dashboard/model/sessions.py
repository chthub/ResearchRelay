"""Read pi session logs incrementally for the conversation view; never writes."""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

TEXT_CAP = 6000


def get(data: Any, *path: Any) -> Any:
    for key in path:
        if isinstance(data, dict):
            data = data.get(key)
        elif isinstance(data, list) and isinstance(key, int) and -len(data) <= key < len(data):
            data = data[key]
        else:
            return None
    return data


def as_dict(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def wall_ts(value: object) -> float | None:
    if isinstance(value, (int, float)):
        return value / 1000 if value > 1e11 else float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def _cap(text: str) -> dict:
    text = str(text)
    if len(text) <= TEXT_CAP:
        return {"text": text}
    return {"text": text[:TEXT_CAP], "full": len(text)}


def _texts(content: Any) -> str:
    if isinstance(content, str):
        return content
    out = []
    for part in content if isinstance(content, list) else []:
        if get(part, "type") == "text":
            out.append(str(get(part, "text") or ""))
        elif get(part, "type") == "image":
            out.append("[image]")
    return "\n".join(out)


def _tool_output(text: str) -> str:
    """Decode JSON-wrapped tool text for display; leave plain text and logs untouched."""

    def value_text(value, level=0):
        if isinstance(value, str):
            try:
                embedded = json.loads(value)
            except (ValueError, TypeError):
                return value
            return value_text(embedded, level) if isinstance(embedded, (dict, list)) else value
        pad = "  " * level
        if isinstance(value, dict):
            return (
                "{\n"
                + ",\n".join(
                    pad
                    + "  "
                    + json.dumps(key, ensure_ascii=False)
                    + ": "
                    + value_text(child, level + 1)
                    for key, child in value.items()
                )
                + "\n"
                + pad
                + "}"
            )
        if isinstance(value, list):
            return (
                "[\n"
                + ",\n".join(pad + "  " + value_text(child, level + 1) for child in value)
                + "\n"
                + pad
                + "]"
            )
        return json.dumps(value, ensure_ascii=False)

    def chunk_text(chunk):
        try:
            value = json.loads(chunk)
        except (ValueError, TypeError):
            return chunk
        return value_text(value) + ("\n" if chunk.endswith("\n") else "")

    # Codemode may surround each independently encoded result with a text marker.
    return "".join(chunk_text(chunk) for chunk in re.split(r"(?m)(^==> text \d+/\d+ <==\n)", text))


# Arguments that best say what a call does, in order of preference.
HINT_KEYS = ("command", "path", "file_path", "filePath", "question", "job_id", "script", "code")
# Host messages that are not a new request; the reminder text comes from harness/engine.py.
REMINDER = "Your turn ended without an accepted response."
QUESTION = re.compile(
    r"The worker on (?:[Ee]xperiment|Study) \d+ asks:|Experiment \d+'s worker has asked"
)


def _line(text: str, size: int = 80) -> str:
    first = next((line.strip() for line in str(text).splitlines() if line.strip()), "")
    return first[:size]


def _hint(name: Any, args: Any) -> str:
    """A few words for the session outline: the command, the file or the question."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            # Codemode stores shortened argument text that may not parse.
            keys = "|".join(HINT_KEYS)
            match = re.search(rf'"(?:{keys})"\s*:\s*"((?:[^"\\]|\\.)*)', args)
            return _line(match[1].replace("\\n", "\n")) if match else ""
    args = as_dict(args)
    if name == "respond":
        response = args.get("response")
        if not isinstance(response, dict):
            return _line(response or "")
        if "verdict" in response:
            return str(response["verdict"])
        if "stop" in response:
            if response["stop"]:
                return f"stop, select {response.get('selection')}"
            if not response.get("experiments"):
                return "wait for running experiments"
            return f"{len(response['experiments'])} experiments"
        return _line(next(iter(response.values()), ""))
    for key in HINT_KEYS:
        if isinstance(args.get(key), str) and args[key].strip():
            return _line(args[key])
    return _line(next((v for v in args.values() if isinstance(v, str)), ""))


def host_message(text: str) -> dict:
    """Name the kind of host message and pick its line for the outline."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if text.startswith(REMINDER):
        return {"src": "reminder", "hint": _line(text)}
    if QUESTION.match(text):
        asked = lines[1] if len(lines) > 1 and lines[0].endswith("asks:") else _line(text)
        return {"src": "question", "hint": asked[:80]}
    return {"src": "request", "hint": _line(text)}


def accepted_respond(message: dict) -> bool:
    """A role handed in its result and the host accepted it."""
    return (
        message.get("role") == "toolResult"
        and message.get("toolName") == "respond"
        and not message.get("isError")
    )


def view_entry(index: int, entry: dict) -> dict | None:
    kind = entry.get("type")
    message = as_dict(entry.get("message"))
    stamp = wall_ts(entry.get("timestamp")) or wall_ts(message.get("timestamp"))
    base: dict[str, Any] = {"i": index, "ts": stamp}
    if kind == "session":
        return {**base, "k": "meta", "text": f"Session started cwd={entry.get('cwd')}"}
    if kind == "model_change":
        return {
            **base,
            "k": "meta",
            "text": f"Model {entry.get('provider')}/{entry.get('modelId')}",
        }
    if kind == "thinking_level_change":
        return {**base, "k": "meta", "text": f"Thinking level {entry.get('thinkingLevel')}"}
    if kind == "compaction":
        summary = entry.get("summary") or ""
        return {**base, "k": "compaction", **_cap(str(summary))}
    if kind == "custom":
        ctype = entry.get("customType")
        data = as_dict(entry.get("data"))
        if ctype == "research_model_call":
            return {
                **base,
                "k": "mcall",
                "phase": data.get("phase"),
                "outcome": data.get("outcome"),
            }
        if ctype == "research_host_ready":
            tools = data.get("tools") or []
            return {
                **base,
                "k": "meta",
                "text": f"Host ready, {len(tools)} tools: {', '.join(map(str, tools))}",
            }
        if ctype in {"harness_ready", "harness_call_request", "harness_tool_request"}:
            # Bridge bookkeeping: the tool call and its result already show the exchange.
            return None
        if ctype == "harness_gpu_request":
            # The tool's hand-off to the host, which runs the job outside the sandbox.
            arguments = json.dumps(as_dict(data.get("args")), ensure_ascii=False)
            return {
                **base,
                "k": "meta",
                **_cap(f"GPU tool call passed to the host: {data.get('name')} {arguments}"),
            }
        if ctype == "harness_question":
            return {
                **base,
                "k": "meta",
                **_cap(f"Question passed to the host for the planner: {data.get('question')}"),
            }
        return {**base, "k": "custom", "ctype": ctype, **_cap(json.dumps(data, ensure_ascii=False))}
    if kind == "custom_message":
        return {
            **base,
            "k": "notice",
            "ctype": entry.get("customType"),
            **_cap(_texts(entry.get("content"))),
        }
    if kind != "message":
        return {**base, "k": "custom", "ctype": kind, **_cap(json.dumps(entry, ensure_ascii=False))}
    role = message.get("role")
    if role == "system":
        return {**base, "k": "system", "sections": len(message.get("sections") or [])}
    if role == "user":
        text = _texts(message.get("content"))
        return {**base, "k": "user", **host_message(text), **_cap(text)}
    if role == "toolResult":
        view = {
            **base,
            "k": "result",
            "call": message.get("toolCallId"),
            "name": message.get("toolName"),
            "err": bool(message.get("isError")),
            **_cap(_tool_output(_texts(message.get("content")))),
        }
        calls = get(message, "details", "calls")
        if isinstance(calls, list):
            # Codemode lists the tools its script called.
            view["calls"] = [
                {
                    "name": get(c, "name"),
                    "hint": _hint(get(c, "name"), get(c, "args")),
                    "err": get(c, "status") == "error",
                }
                for c in calls
            ]
        return view
    if role == "assistant":
        blocks = []
        content = message.get("content")
        for part in content if isinstance(content, list) else []:
            ptype = get(part, "type")
            if ptype == "thinking":
                text = str(get(part, "thinking") or "")
                if text.strip():
                    blocks.append({"t": "thinking", **_cap(text)})
            elif ptype == "text":
                text = str(get(part, "text") or "")
                if text.strip():
                    blocks.append({"t": "text", **_cap(text)})
            elif ptype == "toolCall":
                args = json.dumps(get(part, "arguments"), ensure_ascii=False, indent=1)
                blocks.append(
                    {
                        "t": "call",
                        "id": get(part, "id"),
                        "name": get(part, "name"),
                        "hint": _hint(get(part, "name"), get(part, "arguments")),
                        **_cap(args),
                    }
                )
        usage = as_dict(message.get("usage"))
        return {
            **base,
            "k": "assistant",
            "blocks": blocks,
            "model": message.get("model"),
            "stop": message.get("stopReason"),
            "error": message.get("errorMessage"),
            "ms": message.get("durationMs"),
            "tok": {
                "in": usage.get("input"),
                "out": usage.get("output"),
                "cache": usage.get("cacheRead"),
                "total": usage.get("totalTokens"),
                "cost": get(usage, "cost", "total"),
            },
        }
    return {**base, "k": "custom", "ctype": role, **_cap(json.dumps(message, ensure_ascii=False))}


class SessionFile:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.entries: list[dict] = []
        self.offsets: list[int] = []  # byte offset of each raw line (for full text)
        self.system: dict | None = None
        self.stats = {
            "tokens": 0,
            "context_tokens": None,
            "cost": 0.0,
            "calls": 0,
            "tools": {},
            "errors": 0,
            "first": None,
            "last": None,
            "last_tool": None,
            "model": None,
            "thinking": None,
            "tools_avail": None,
            # working turns: [start, end, open]; a turn opens on a user/notice message
            # and closes on an assistant reply that does not call tools or on an
            # accepted respond result
            "turns": [],
        }
        self.responded = False
        self.lock = threading.Lock()

    def update(self) -> None:
        with self.lock:
            try:
                size = self.path.stat().st_size
            except OSError:
                return
            if size < self.offset:
                self.__init__(self.path)  # type: ignore[misc]
            if size == self.offset:
                return
            with self.path.open("rb") as handle:
                handle.seek(self.offset)
                data = handle.read(size - self.offset)
            pos = self.offset
            for raw in data.split(b"\n")[:-1]:  # last piece is partial or empty
                start = pos
                pos += len(raw) + 1
                if not raw.strip():
                    continue
                try:
                    entry = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(entry, dict):
                    continue
                self._account(entry)
                view = view_entry(len(self.entries), entry)
                if view is not None:
                    self.entries.append(view)
                    self.offsets.append(start)
            self.offset = pos

    def _account(self, entry: dict) -> None:
        message = as_dict(entry.get("message"))
        stamp = wall_ts(entry.get("timestamp")) or wall_ts(message.get("timestamp"))
        st = self.stats
        if stamp:
            st["first"] = st["first"] or stamp
            st["last"] = stamp
            self._turn(entry, message, stamp)
        if entry.get("type") == "compaction":
            # Pre-compaction usage no longer describes the current context.
            st["context_tokens"] = None
        if message.get("role") == "system":
            self.system = message
        if entry.get("type") == "model_change":
            st["model"] = f"{entry.get('provider')}/{entry.get('modelId')}"
        elif entry.get("type") == "thinking_level_change":
            st["thinking"] = entry.get("thinkingLevel")
        elif entry.get("customType") == "research_host_ready":
            tools = get(entry, "data", "tools")
            st["tools_avail"] = [str(t) for t in tools] if isinstance(tools, list) else None
        if message.get("role") == "assistant":
            usage = as_dict(message.get("usage"))
            st["calls"] += 1
            st["tokens"] += usage.get("totalTokens") or 0
            context_tokens = sum(
                usage.get(key) or 0 for key in ("input", "output", "cacheRead", "cacheWrite")
            ) or usage.get("totalTokens", 0)
            if (
                message.get("stopReason") not in {"error", "aborted"}
                and not message.get("errorMessage")
                and context_tokens > 0
            ):
                st["context_tokens"] = context_tokens
            cost = get(usage, "cost", "total")
            st["cost"] += cost if isinstance(cost, (int, float)) else 0
            if message.get("stopReason") == "error" or message.get("errorMessage"):
                st["errors"] += 1
            for part in message.get("content") or []:
                if get(part, "type") == "toolCall":
                    name = str(get(part, "name"))
                    st["tools"][name] = st["tools"].get(name, 0) + 1
                    st["last_tool"] = [stamp, name]
        if message.get("role") == "toolResult" and message.get("isError"):
            st["errors"] += 1

    def _turn(self, entry: dict, message: dict, stamp: float) -> None:
        turns = self.stats["turns"]
        role = message.get("role")
        is_open = bool(turns) and turns[-1][2]
        if is_open:
            turns[-1][1] = stamp
        elif role == "assistant" and self.responded:
            # The model kept going after an accepted respond: still the same turn.
            turns[-1][1:] = [stamp, True]
            is_open = True
        elif role == "user" or entry.get("type") == "custom_message" or role == "assistant":
            turns.append([stamp, stamp, True])
            is_open = True
        if role in {"user", "assistant"} or entry.get("type") == "custom_message":
            self.responded = False
        if is_open and role == "assistant" and message.get("stopReason") != "toolUse":
            turns[-1][2] = False
        if is_open and accepted_respond(message):
            # The current protocol ends a turn with the accepted respond result, not a reply.
            turns[-1][2] = False
            self.responded = True

    def full_text(self, index: int, block: int | None) -> str:
        with self.path.open("rb") as handle:
            handle.seek(self.offsets[index])
            entry = json.loads(handle.readline())
        message = as_dict(entry.get("message"))
        if block is None:
            if entry.get("type") == "custom_message":
                return _texts(entry.get("content"))
            if entry.get("type") == "compaction":
                return str(entry.get("summary") or "")
            if entry.get("type") == "custom":
                return json.dumps(entry.get("data"), ensure_ascii=False)
            content = _texts(message.get("content"))
            return _tool_output(content) if message.get("role") == "toolResult" else content
        view = view_entry(index, entry) or {}
        part = (view.get("blocks") or [])[block]
        content = [p for p in message.get("content") or [] if self._shown(p)][block]
        if part.get("t") == "thinking":
            return str(content.get("thinking") or "")
        if part.get("t") == "text":
            return str(content.get("text") or "")
        return json.dumps(content.get("arguments"), ensure_ascii=False, indent=1)

    @staticmethod
    def _shown(part: Any) -> bool:
        ptype = get(part, "type")
        if ptype == "thinking":
            return bool(str(get(part, "thinking") or "").strip())
        if ptype == "text":
            return bool(str(get(part, "text") or "").strip())
        return ptype == "toolCall"


# ---------- run registry ----------
