"""Observed Pi session state, independent of any completion policy."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class PiState:
    settled: bool = False
    running: bool = False
    settled_at: float = field(default_factory=time.monotonic)
    final_stop_reason: str | None = None
    assistant_messages: int = 0
    reported_tokens: int = 0

    def observe(self, event: dict) -> None:
        """Only native events change observed state; a response is never completion."""
        kind = event.get("type")
        if kind in {"agent_start", "turn_start"}:
            self.settled, self.running = False, True
        elif kind == "agent_settled":
            self.settled, self.running = True, False
            self.settled_at = time.monotonic()
        elif kind == "message_end" and event.get("message", {}).get("role") == "assistant":
            message = event["message"]
            self.assistant_messages += 1
            self.reported_tokens += message.get("usage", {}).get("totalTokens", 0)
            self.final_stop_reason = message.get("stopReason")
