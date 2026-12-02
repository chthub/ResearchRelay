"""Host-side Anthropic usage ledger; run this module to print the recorded USD total."""

from __future__ import annotations

import fcntl
import json
import math
import os
from decimal import Decimal, DecimalException, InvalidOperation
from pathlib import Path
from typing import TextIO

from ..common import RelayError, load_json, utc_now
from .claude import NAME, key_file

LIMIT_ENV = "RELAY_CLAUDE_SPEND_LIMIT_USD"
FILE_ENV = "RELAY_CLAUDE_SPEND_FILE"
TOKEN_RATES = {
    "input_tokens": "input",
    "output_tokens": "output",
    "cache_creation_input_tokens": "cacheWrite",
    "cache_read_input_tokens": "cacheRead",
}
JSON_ERRORS = (ValueError, TypeError, KeyError, RecursionError)


def ledger_path() -> Path:
    return Path(os.environ.get(FILE_ENV, key_file() + ".spend.jsonl")).expanduser()


def ledger_total(path: Path) -> Decimal:
    try:
        ledger = path.open(encoding="utf-8")
    except FileNotFoundError:
        return Decimal(0)
    with ledger:
        fcntl.flock(ledger, fcntl.LOCK_SH)
        total = Decimal(0)
        for line in ledger:
            usd = json.loads(line, parse_float=Decimal)["usd"]
            if usd is not None:
                total += _amount(usd)
        return total


def _amount(value: object) -> Decimal:
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("Expected a finite, nonnegative amount") from None
    if not amount.is_finite() or amount < 0:
        raise ValueError("Expected a finite, nonnegative amount")
    return amount


def _open_append(path: Path) -> TextIO:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    return os.fdopen(fd, "a", encoding="utf-8")


def _price_table(cost: dict) -> list[tuple[int, dict[str, Decimal]]]:
    def rates(entry: dict) -> dict[str, Decimal]:
        return {rate: _amount(entry[rate]) for rate in TOKEN_RATES.values()}

    tiers = sorted(cost.get("tiers", []), key=lambda tier: tier["inputTokensAbove"], reverse=True)
    # The base rate matches any nonnegative input token count.
    return [(tier["inputTokensAbove"], rates(tier)) for tier in tiers] + [(-1, rates(cost))]


class ClaudeSpend:
    # Anthropic's Messages request limit, also in Pi's Claude model catalog.
    max_request_bytes = 32 * 1024 * 1024

    def __init__(self, limit: Decimal, path: Path, model: str, descriptor: dict):
        self.limit, self.path, self.model = limit, path, model
        self.failed = False
        self.rates = _price_table(descriptor["cost"])
        self.fallback_rates = {
            fallback["model"]: _price_table(fallback["cost"])
            for fallback in (descriptor.get("compat") or {}).get("allowedFallbackModels", [])
            if fallback["provider"] == NAME
        }
        # Check that the ledger can be opened for appending before any request is sent.
        _open_append(path).close()

    def reached(self) -> bool:
        if self.failed:
            raise OSError("Could not append Anthropic spend record")
        try:
            return ledger_total(self.path) >= self.limit
        except (*JSON_ERRORS, DecimalException):
            raise OSError("Could not read Anthropic spend ledger") from None

    def matches_model(self, body: bytes) -> bool:
        try:
            request = json.loads(body)
            return isinstance(request, dict) and request.get("model") == self.model
        except JSON_ERRORS:
            return False

    def price(self, tokens: dict[str, int], long_cache_write: int, response_model: str) -> Decimal:
        input_tokens = sum(tokens.get(key, 0) for key in TOKEN_RATES if key != "output_tokens")
        table = self.fallback_rates.get(response_model, self.rates)
        rates = next(rates for threshold, rates in table if input_tokens > threshold)
        total = sum(tokens.get(key, 0) * rates[rate] for key, rate in TOKEN_RATES.items())
        # Pi prices 1-hour cache writes at twice the input rate.
        total += long_cache_write * (2 * rates["input"] - rates["cacheWrite"])
        return total / 1_000_000

    def observe(self) -> ResponseUsage:
        return ResponseUsage(self)

    def append(self, row: dict) -> bool:
        try:
            with _open_append(self.path) as ledger:
                fcntl.flock(ledger, fcntl.LOCK_EX)
                ledger.write(json.dumps(row, allow_nan=False) + "\n")
        except (OSError, ValueError):
            self.failed = True
            return False
        return True


def configured_spend(run: Path, model: str | None) -> ClaudeSpend | None:
    raw_limit = os.environ.get(LIMIT_ENV)
    if raw_limit is None:
        return None
    try:
        limit = _amount(raw_limit)
        if not limit:
            raise ValueError
    except ValueError:
        raise RelayError(f"{LIMIT_ENV} must be a positive finite number") from None
    try:
        if model is None:
            raise ValueError
        models = load_json(run / "pi-home/models.json")["providers"][NAME]["models"]
        (descriptor,) = [entry for entry in models if entry["id"] == model]
        return ClaudeSpend(limit, ledger_path(), model, descriptor)
    except (KeyError, ValueError, TypeError):
        raise RelayError(
            "The Anthropic spend cap needs prices for the role model in its snapshot"
        ) from None
    except OSError:
        raise RelayError("Could not open the Anthropic spend ledger for appending") from None


class ResponseUsage:
    """Observe a response without changing or delaying its streamed payload."""

    def __init__(self, spend: ClaudeSpend):
        self.spend = spend
        self.stream = False
        self.stopped = False
        self.reason: str | None = None
        self.buffer = bytearray()
        self.data: list[bytearray] = []
        self.tokens: dict[str, int] = {}
        self.long_cache_write = 0
        self.response_model = spend.model

    def start(self, status: int, content_type: str, encoding: str) -> None:
        if not 200 <= status < 300:
            self.reason = f"upstream HTTP {status}"
        elif encoding.strip().lower() not in {"", "identity"}:
            self.reason = "unsupported response encoding"
        self.stream = content_type.split(";", 1)[0].strip().lower() == "text/event-stream"

    def _update(self, usage: object) -> None:
        if not isinstance(usage, dict):
            raise ValueError
        for key in TOKEN_RATES:
            value = usage.get(key)
            if value is not None:
                self.tokens[key] = _token_count(value)
        cache = usage.get("cache_creation")
        if cache is not None:
            if not isinstance(cache, dict):
                raise ValueError
            if cache.get("ephemeral_1h_input_tokens") is not None:
                self.long_cache_write = _token_count(cache["ephemeral_1h_input_tokens"])

    def _message(self, message: object) -> None:
        if not isinstance(message, dict):
            raise ValueError
        model = message.get("model")
        if isinstance(model, str) and model in self.spend.fallback_rates:
            self.response_model = model
        self._update(message["usage"])

    def _event(self, data: bytes) -> None:
        event = json.loads(data)
        kind = event["type"]
        if kind == "message_start":
            self._message(event["message"])
        elif kind == "message_delta" and event.get("usage") is not None:
            # Anthropic deltas contain cumulative counts, not increments.
            self._update(event["usage"])
        elif kind == "message_stop":
            self.stopped = True
        elif kind == "error":
            self.reason = "upstream stream error"

    def feed(self, chunk: bytes) -> None:
        if self.reason is not None:
            return
        self.buffer.extend(chunk)
        if not self.stream:
            return
        *lines, pending = self.buffer.split(b"\n")
        self.buffer = pending
        try:
            for line in lines:
                line = line.removesuffix(b"\r")
                if line.startswith(b"data:"):
                    self.data.append(line[5:].removeprefix(b" "))
                elif not line and self.data:
                    self._event(b"\n".join(self.data))
                    self.data.clear()
        except JSON_ERRORS:
            self.reason = "malformed response usage or SSE event"

    def finish(self, *, complete: bool) -> bool:
        usd = None
        if self.reason is None:
            if (self.stream and not self.stopped) or (not self.stream and not complete):
                self.reason = "response interrupted"
            else:
                try:
                    if not self.stream:
                        self._message(json.loads(self.buffer))
                    if (
                        not {"input_tokens", "output_tokens"} <= self.tokens.keys()
                        or self.long_cache_write > self.tokens.get("cache_creation_input_tokens", 0)
                    ):
                        raise ValueError
                    amount = float(
                        self.spend.price(self.tokens, self.long_cache_write, self.response_model)
                    )
                    if not math.isfinite(amount):
                        raise ValueError
                    usd = amount
                except (*JSON_ERRORS, OverflowError, DecimalException):
                    self.reason = "missing or malformed response usage"
        missing = 0 if self.reason is None else None
        row = {
            "utc": utc_now(), "model": self.spend.model,
            **{key: self.tokens.get(key, missing) for key in TOKEN_RATES},
            "usd": usd,
        }
        if self.response_model != self.spend.model:
            row["response_model"] = self.response_model
        if self.reason is not None:
            row["reason"] = self.reason
        return self.spend.append(row)


def _token_count(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError
    return value


if __name__ == "__main__":
    print(ledger_total(ledger_path()))
