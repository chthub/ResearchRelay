"""Observed Pi session state, independent of any completion policy."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PiState:
    settled: bool = False

    def observe(self, event: dict) -> None:
        """Only native events change observed state; a response is never completion."""
        kind = event.get("type")
        if kind in {"agent_start", "turn_start"}:
            self.settled = False
        elif kind == "agent_settled":
            self.settled = True
