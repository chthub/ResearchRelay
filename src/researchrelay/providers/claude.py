"""Anthropic's Messages API through a host-side model relay and Pi's bundled catalog."""

from __future__ import annotations

import copy
import os
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from pathlib import Path

from ..common import RelayError, load_json, write_json
from ..modelrelay import ModelRelay, route_model
from .base import MODEL_FIELDS, Provider, ProviderResources, secret_line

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


def snapshot(catalog: Path, output: Path, model_id: str = MODEL) -> dict:
    """Copy one model descriptor; no host credential is needed to write it."""
    entries = load_json(catalog).get(API, {}).values()
    candidates = [m for m in entries if m.get("id") == model_id and m.get("type") == "chat"]
    if len(candidates) != 1:
        raise RelayError(f"Anthropic chat model {model_id!r} missing from the Pi catalog")
    model = copy.deepcopy(candidates[0])
    if model.pop("provider", None) != NAME or set(model) - MODEL_FIELDS:
        raise RelayError("Unexpected Anthropic model descriptor; review before snapshotting")
    if model.get("baseUrl") != URL or model.get("api") != API:
        raise RelayError("Anthropic model is not on the reviewed public endpoint")
    write_json(
        output,
        {
            "providers": {
                NAME: {
                    "baseUrl": URL,
                    "api": API,
                    "apiKey": "$" + KEY_ENV,
                    "models": [model],
                }
            }
        },
    )
    return {
        "provider": NAME,
        "model": model_id,
        "context_window": model.get("contextWindow"),
        "max_tokens": model.get("maxTokens"),
        "output": str(output),
        "model_called": False,
        "credentials_copied": False,
    }


class ClaudeProvider(Provider):
    name = NAME
    default_model = MODEL
    harness = True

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

    def secret_files(self) -> Mapping[str, str]:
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
        from .claude_spend import configured_spend

        key = claude_key()
        spend = configured_spend(run, config.get("model"))
        route_model(run, NAME, api_key=PLACEHOLDER_KEY)
        resources.model_socket = private / "m.sock"
        stack.enter_context(ModelRelay(
            resources.model_socket, run / "logs/network.jsonl", UPSTREAM_HOST, MESSAGES_PATH,
            lambda: key, credential_header="x-api-key", spend=spend,
        ))

    def snapshot(
        self, out: Path, *, profile_dir: Path | None, model: str | None, catalog: Path | None
    ) -> dict:
        return snapshot(catalog or CATALOG, out, model or MODEL)


PROVIDER = ClaudeProvider()
