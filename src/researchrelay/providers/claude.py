"""Anthropic's Messages API through a host-side model relay and Pi's bundled catalog."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from decimal import Decimal, DecimalException, InvalidOperation
from pathlib import Path
from typing import TextIO

from ..common import RelayError, load_json, utc_now
from ..modelrelay import ModelRelay, route_model
from .base import Provider, ProviderResources, secret_line, snapshot_catalog_model

NAME = "anthropic"
MODEL = "claude-haiku-5-5"
UPSTREAM_HOST = "api.anthropic.com"
URL = f"https://{UPSTREAM_HOST}"
# Pi 1.7.0 calls beta.messages.create, not the SDK's token-count endpoint.
MESSAGES_PATH = "/v1/messages?beta=true"
PLACEHOLDER_KEY = "model-relay-placeholder"
API = "anthropic-messages"
KEY_ENV = "RELAY_CLAUDE_API_KEY"
KEY_FILE_ENV = "RELAY_CLAUDE_KEY_FILE"
LIMIT_ENV = "RELAY_CLAUDE_SPEND_LIMIT_USD"
FILE_ENV = "RELAY_CLAUDE_SPEND_FILE"
# Pi's getSupportedThinkingLevels in pi-ai/dist/models.js.
THINKING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
DEFAULT_KEY_FILE = "~/.config/anthropic/api-key"
CATALOG = (
    Path(__file__).resolve().parents[3]
    / "node_modules/@earendil-works/pi-ai/dist/providers/data/anthropic.json"
)


def key_file() -> str:
    return os.environ.get(KEY_FILE_ENV, DEFAULT_KEY_FILE)


def claude_key() -> str:
    return secret_line(KEY_FILE_ENV, DEFAULT_KEY_FILE, "Anthropic key")


def ledger_path() -> Path:
    return Path(os.environ.get(FILE_ENV, key_file() + ".spend.jsonl")).expanduser()


def _amount(value: object) -> Decimal:
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("Expected a finite, nonnegative amount") from None
    if not amount.is_finite() or amount < 0:
        raise ValueError("Expected a finite, nonnegative amount")
    return amount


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


def _open_append(path: Path) -> TextIO:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    return os.fdopen(fd, "a", encoding="utf-8")


class _Spend:
    def __init__(self, limit: Decimal, path: Path):
        self.limit, self.path = limit, path
        self.failed = False
        _open_append(path).close()

    def allow(self) -> bool:
        if self.failed:
            raise OSError("Could not append Anthropic spend record")
        try:
            return ledger_total(self.path) < self.limit
        except (ValueError, TypeError, KeyError, RecursionError, DecimalException):
            raise OSError("Could not read Anthropic spend ledger") from None

    def record(self, model: str, usd: float) -> None:
        try:
            _amount(usd)
        except ValueError:
            return
        try:
            with _open_append(self.path) as ledger:
                fcntl.flock(ledger, fcntl.LOCK_EX)
                ledger.write(json.dumps({"utc": utc_now(), "model": model, "usd": usd}) + "\n")
        except OSError:
            self.failed = True


def _configured_spend() -> _Spend | None:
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
        return _Spend(limit, ledger_path())
    except OSError:
        raise RelayError("Could not open the Anthropic spend ledger for appending") from None


def snapshot(catalog: Path, output: Path, model_id: str = MODEL) -> dict:
    """Copy one model descriptor; no host credential is needed to write it."""
    return snapshot_catalog_model(
        catalog, output, model_id, NAME, API, URL, KEY_ENV,
        label="Anthropic",
        missing_model=f"Anthropic chat model {model_id!r} missing from the Pi catalog",
    )


class ClaudeProvider(Provider):
    name = NAME

    def validate_role(self, role: str, config: dict) -> None:
        model_id = config["model"]
        snapshot = config.get("snapshot", config.get("models"))
        try:
            if not isinstance(snapshot, (str, Path, dict)):
                raise TypeError
            data = snapshot if isinstance(snapshot, dict) else load_json(Path(snapshot))
            (model,) = [m for m in data["providers"][NAME]["models"] if m["id"] == model_id]
        except (OSError, ValueError, KeyError, TypeError):
            raise RelayError(f"{role}: Anthropic snapshot needs model {model_id!r}") from None
        supported = ["off"]
        if model.get("reasoning"):
            mapping = model.get("thinkingLevelMap") or {}
            supported = [
                level for level in THINKING_LEVELS
                if mapping.get(level, level) is not None
                and (level not in {"xhigh", "max"} or level in mapping)
            ]
        if config["thinking"] not in supported:
            raise RelayError(
                f"{role}: {model_id} does not support thinking {config['thinking']!r}; "
                f"supported levels: {', '.join(supported)}"
            )

    def secret_files(self, config: dict | None = None) -> Mapping[str, str]:
        return {key_file(): "ANTHROPIC_API_KEY"}

    def acquire(
        self,
        stack: ExitStack,
        run: Path,
        private: Path,
        config: dict,
        resources: ProviderResources,
        on_refresh: Callable[[str, bool], None] | None,
    ) -> None:
        key = claude_key()
        spend = _configured_spend()
        if spend is not None:
            resources.on_call = spend.record
        route_model(run, NAME, api_key=PLACEHOLDER_KEY)
        resources.model_socket = private / "m.sock"
        stack.enter_context(ModelRelay(
            resources.model_socket, run / "logs/network.jsonl", UPSTREAM_HOST, MESSAGES_PATH,
            lambda: key, credential_header="x-api-key",
            allow=spend.allow if spend is not None else None,
            deny_message="The local spend cap of this Anthropic key has been reached.",
        ))

    def snapshot(
        self, out: Path, *, profile_dir: Path | None, model: str | None, catalog: Path | None
    ) -> dict:
        return snapshot(catalog or CATALOG, out, model or MODEL)


PROVIDER = ClaudeProvider()
