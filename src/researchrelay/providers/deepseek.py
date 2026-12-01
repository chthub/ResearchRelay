"""DeepSeek's public API through a host-side model relay and Pi's bundled catalog."""

from __future__ import annotations

import copy
import os
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from pathlib import Path

from ..common import RelayError, load_json, write_json
from ..modelrelay import ModelRelay, route_model
from .base import MODEL_FIELDS, Provider, ProviderResources, secret_line

NAME = "deepseek"
MODEL = "deepseek-flash"
UPSTREAM_HOST = "api.deepseek.com"
URL = f"https://{UPSTREAM_HOST}"
COMPLETIONS_PATH = "/chat/completions"
PLACEHOLDER_KEY = "model-relay-placeholder"
API = "openai-completions"
KEY_ENV = "RELAY_DEEPSEEK_API_KEY"
KEY_FILE_ENV = "RELAY_DEEPSEEK_KEY_FILE"
DEFAULT_KEY_FILE = "~/.config/deepseek/api-key"
CATALOG = (
    Path(__file__).resolve().parents[3]
    / "node_modules/@earendil-works/pi-ai/dist/providers/data/deepseek.json"
)


def key_file() -> str:
    return os.environ.get(KEY_FILE_ENV, DEFAULT_KEY_FILE)


def deepseek_key() -> str:
    return secret_line(KEY_FILE_ENV, DEFAULT_KEY_FILE, "DeepSeek key")


def snapshot(catalog: Path, output: Path, model_id: str = MODEL) -> dict:
    """One model from Pi's bundled DeepSeek catalog; the key is an env reference, never read."""
    entries = load_json(catalog).get(API, {}).values()
    candidates = [m for m in entries if m.get("id") == model_id and m.get("type") == "chat"]
    if len(candidates) != 1:
        raise RelayError("Expected DeepSeek model missing from Pi's bundled catalog")
    model = copy.deepcopy(candidates[0])
    if model.pop("provider", None) != NAME or set(model) - MODEL_FIELDS:
        raise RelayError("Unexpected DeepSeek model descriptor; review before snapshotting")
    if model.get("baseUrl") != URL or model.get("api") != API:
        raise RelayError("DeepSeek model is not on the reviewed public endpoint")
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
    from ..evidence import check_secrets

    check_secrets(output)
    return {
        "provider": NAME,
        "model": model_id,
        "context_window": model.get("contextWindow"),
        "max_tokens": model.get("maxTokens"),
        "output": str(output),
        "model_called": False,
        "credentials_read": False,
    }


class DeepSeekProvider(Provider):
    name = NAME
    default_model = MODEL
    harness = True

    def secret_files(self) -> Mapping[str, str]:
        return {key_file(): "DEEPSEEK_API_KEY"}

    def acquire(
        self,
        stack: ExitStack,
        run: Path,
        private: Path,
        config: dict,
        resources: ProviderResources,
        on_refresh: Callable[[str, bool], None] | None,
    ) -> None:
        key = deepseek_key()
        route_model(run, NAME, api_key=PLACEHOLDER_KEY)
        resources.model_socket = private / "m.sock"
        stack.enter_context(ModelRelay(
            resources.model_socket, run / "logs/network.jsonl", UPSTREAM_HOST, COMPLETIONS_PATH,
            lambda: key,
        ))

    def snapshot(
        self, out: Path, *, profile_dir: Path | None, model: str | None, catalog: Path | None
    ) -> dict:
        return snapshot(catalog or CATALOG, out, model or MODEL)


PROVIDER = DeepSeekProvider()
