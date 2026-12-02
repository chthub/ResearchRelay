"""DeepSeek's public API through a host-side model relay and Pi's bundled catalog."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from pathlib import Path

from ..modelrelay import ModelRelay, route_model
from .base import Provider, ProviderResources, secret_line, snapshot_catalog_model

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
    """Copy one model from Pi's bundled DeepSeek catalog and scan it for known secrets."""
    result = snapshot_catalog_model(
        catalog, output, model_id, NAME, API, URL, KEY_ENV,
        label="DeepSeek",
        missing_model="Expected DeepSeek model missing from Pi's bundled catalog",
    )

    from ..evidence import check_secrets

    check_secrets(output)
    return result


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
