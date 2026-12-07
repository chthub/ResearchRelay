"""Observed Pi session state, independent of any completion policy."""

from __future__ import annotations

import re
from dataclasses import dataclass

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")


@dataclass
class PiState:
    settled: bool = False
    async_bash_pending: bool = False
    agent_starts: int = 0

    def observe(self, event: dict) -> None:
        """Only native events change observed state; a response is never completion."""
        kind = event.get("type")
        if kind == "agent_start":
            self.agent_starts += 1
        if kind in {"agent_start", "turn_start"}:
            self.settled = False
        elif kind == "agent_settled":
            self.settled = True
        elif (
            kind == "extension_ui_request"
            and event.get("method") == "setStatus"
            and event.get("statusKey") == "async-bash"
        ):
            text = event.get("statusText")
            self.async_bash_pending = isinstance(text, str) and bool(_ANSI.sub("", text).strip())

    def observe_response(self, record: dict) -> None:
        """A started or queued prompt invalidates any earlier agent_settled in wire order."""
        if (
            record.get("command") == "prompt"
            and record.get("success")
            and (record.get("data") or {}).get("disposition") in {"started", "queued"}
        ):
            self.settled = False
