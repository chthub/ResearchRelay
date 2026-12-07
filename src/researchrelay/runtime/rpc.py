"""Pi 1.7.0 JSONL transport: bytes, correlation and bounded nonblocking pipe I/O.

LF is the only delimiter. The trajectory keeps completed content and control events,
including invalid records and EOF tails. Invalid records are never delivered as events.
The owner decides whether a protocol error should stop its workflow.
"""

from __future__ import annotations

import json
import os
import selectors
from collections.abc import Callable
from dataclasses import dataclass
from typing import IO

from ..common import RelayError


@dataclass
class Command:
    id: str
    response: dict | None = None
    error: str | None = None

    @property
    def finished(self) -> bool:
        return self.response is not None or self.error is not None


def _invalid_constant(value: str) -> None:
    raise ValueError(f"non-JSON constant {value}")


def compact_record(record: dict) -> dict | None:
    """Keep completed content and control events, not streaming/UI duplicates."""
    kind = record["type"]
    if kind in {"message_update", "message_start", "tool_execution_update"}:
        return None
    if kind == "agent_end":
        return {key: value for key, value in record.items() if key != "messages"}
    if kind == "turn_end":
        return {
            key: value for key, value in record.items() if key not in {"message", "toolResults"}
        }
    return record


class RpcTransport:
    """One instance's transport; poll() never waits for a command response.

    The caller owns the process streams. Command tickets retain responses;
    the transport retains only outstanding commands.
    """

    def __init__(
        self,
        stdin: IO[bytes],
        raw: IO[bytes],
        on_event: Callable[[dict], None],
        *,
        stdout: IO[bytes],
        on_error: Callable[[str], None] | None = None,
        on_response: Callable[[dict], None] | None = None,
    ):
        self.stdin, self.raw = stdin, raw
        self.raw.write(b'{"type":"trajectory_policy","mode":"completed_content"}\n')
        self.on_event, self.on_error, self.on_response = on_event, on_error, on_response
        self.partial = bytearray()
        self.pending: dict[str, Command] = {}
        self.protocol_errors = 0
        self.eof = self.closed = self.closing_input = False
        self._sequence = 0
        self._outgoing = bytearray()
        self._selector = selectors.DefaultSelector()
        os.set_blocking(stdout.fileno(), False)
        os.set_blocking(stdin.fileno(), False)
        self._selector.register(stdout, selectors.EVENT_READ)

    def _error(self, reason: str) -> None:
        self.protocol_errors += 1
        if self.on_error:
            self.on_error(reason)

    def feed(self, chunk: bytes) -> None:
        if self.eof or self.closed:
            raise RelayError("RPC stdout is closed")
        # Byte-oriented scanning avoids splitting UTF-8 and U+2028/U+2029.
        pieces = chunk.split(b"\n")
        for index, piece in enumerate(pieces):
            terminated = index < len(pieces) - 1
            self.partial.extend(piece)
            if not terminated:
                continue
            line = bytes(self.partial).removesuffix(b"\r")
            self.partial.clear()
            try:
                record = json.loads(line.decode("utf-8"), parse_constant=_invalid_constant)
                if not isinstance(record, dict) or not isinstance(record.get("type"), str):
                    raise ValueError("record must be an object with a type")
            except (ValueError, UnicodeError):
                self.raw.write(line + b"\n")
                self._error("Invalid RPC JSONL record")
                continue
            archived = compact_record(record)
            if archived is not None:
                self.raw.write(
                    (json.dumps(archived, ensure_ascii=False) + "\n").encode(
                        "utf-8", errors="replace"
                    )
                )
            if record["type"] == "response":
                identifier = record.get("id")
                ticket = self.pending.get(identifier) if isinstance(identifier, str) else None
                if ticket is None:
                    self._error("RPC response has no outstanding command ID")
                else:
                    ticket.response = record
                    del self.pending[ticket.id]
                    if self.on_response is not None:
                        self.on_response(record)
            else:
                self.on_event(record)

    def send(self, command: dict) -> Command | None:
        if self.closed or self.closing_input or self.eof:
            raise BrokenPipeError("RPC input is closed")
        record = dict(command)
        # Extension UI responses echo an external ID and have no normal response.
        ui_response = record.get("type") == "extension_ui_response"
        identifier = record.get("id")
        if not ui_response and identifier is None:
            self._sequence += 1
            identifier = f"rpc-{self._sequence}"
            record["id"] = identifier
        if not isinstance(identifier, str) or not isinstance(record.get("type"), str):
            raise RelayError("RPC command needs a string type and ID")
        encoded = (json.dumps(record, allow_nan=False) + "\n").encode("utf-8")
        ticket = None if ui_response else Command(identifier)
        if ticket:
            self.pending[identifier] = ticket
        self._outgoing.extend(encoded)
        if self.stdin not in self._selector.get_map():
            self._selector.register(self.stdin, selectors.EVENT_WRITE)
        return ticket

    def poll(self, timeout: float = 0.0) -> None:
        """One bounded select/read/write batch, so owners can check deadlines."""
        if self.closed:
            return
        for key, mask in self._selector.select(timeout):
            if mask & selectors.EVENT_READ:
                try:
                    chunk = os.read(key.fd, 65536)
                except BlockingIOError:
                    continue
                if chunk:
                    self.feed(chunk)
                else:
                    self._selector.unregister(key.fileobj)
                    self.finish_stdout()
            elif mask & selectors.EVENT_WRITE:
                try:
                    written = os.write(key.fd, self._outgoing[:65536])
                except BlockingIOError:
                    continue
                except BrokenPipeError:
                    self._outgoing.clear()
                    self._selector.unregister(key.fileobj)
                    self._fail_pending("RPC stdin broken pipe")
                    self.closing_input = True
                    self.stdin.close()
                    continue
                del self._outgoing[:written]
                if not self._outgoing:
                    self._selector.unregister(key.fileobj)
                    if self.closing_input:
                        self.stdin.close()

    def close_input(self) -> None:
        """Flush queued commands on subsequent polls, then close stdin orderly."""
        if self.closing_input:
            return
        self.closing_input = True
        if not self._outgoing:
            self.stdin.close()

    def _fail_pending(self, reason: str) -> None:
        for ticket in self.pending.values():
            ticket.error = reason
        self.pending.clear()

    def finish_stdout(self) -> None:
        if self.eof:
            return
        self.eof = True
        if self.partial:
            self.raw.write(self.partial)
            self._error("RPC EOF with unterminated frame")
        self.partial.clear()
        self._fail_pending("RPC stdout EOF before response")

    def close(self) -> None:
        """Idempotent local disposal; does not claim the Pi session settled."""
        if self.closed:
            return
        self.finish_stdout()
        self._fail_pending("RPC transport closed")
        self._selector.close()
        self._outgoing.clear()
        self.closed = True
