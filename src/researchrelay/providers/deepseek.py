"""DeepSeek's public API through the logged proxy, with one model from Pi's bundled catalog.

The snapshot copies one catalog entry and names the key variable, which only the host
controller sets (Pi's built-in provider would otherwise read DEEPSEEK_API_KEY). Not wired
into harness roles: it has no provider-attempt accounting there.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from pathlib import Path

from ..common import RelayError, load_json, write_json
from .base import MODEL_FIELDS, Provider, ProviderResources, secret_line, snapshot_host

NAME = "deepseek"
MODEL = "deepseek-flash"
URL = "https://api.deepseek.com"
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
    proxied = True
    sandbox_env = frozenset({KEY_ENV})

    def secret_files(self) -> Mapping[str, str]:
        return {key_file(): "DEEPSEEK_API_KEY"}

    def endpoint_hosts(self, config: dict, models: dict) -> list[str]:
        return [snapshot_host(config, models)]

    def acquire(
        self,
        stack: ExitStack,
        run: Path,
        private: Path,
        config: dict,
        resources: ProviderResources,
        on_refresh: Callable[[str, bool], None] | None,
    ) -> None:
        resources.secrets[KEY_ENV] = deepseek_key()

    def snapshot(
        self, out: Path, *, profile_dir: Path | None, model: str | None, catalog: Path | None
    ) -> dict:
        return snapshot(catalog or CATALOG, out, model or MODEL)


PROVIDER = DeepSeekProvider()
