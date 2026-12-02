"""A local GLM gateway on host loopback, reached through the host-side model relay."""

from __future__ import annotations

import copy
import os
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from pathlib import Path

from ..agentbox import MODEL_PORT
from ..common import RelayError, load_json, write_json
from ..modelrelay import ModelRelay, route_model
from .base import MODEL_FIELDS, Provider, ProviderResources, secret_line

NAME = "glm-local"
MODEL = "glm-5.3-flash-local"
BASE_PATH = "/v1"
URL = f"http://127.0.0.1:{MODEL_PORT}{BASE_PATH}"
TARGET = ("127.0.0.1", MODEL_PORT)
COMPLETIONS_PATH = f"{BASE_PATH}/chat/completions"
PLACEHOLDER_KEY = "model-relay-placeholder"
# Descriptors name this variable, as freeze requires; it is never set. The role copy gets
# PLACEHOLDER_KEY and the host relay adds the real token.
KEY_ENV = "RELAY_GLM_TOKEN"
TOKEN_FILE_ENV = "RELAY_GLM_TOKEN_FILE"
DEFAULT_TOKEN_FILE = "~/.config/glm/gateway-token"


def glm_token() -> str:
    return secret_line(TOKEN_FILE_ENV, DEFAULT_TOKEN_FILE, "GLM token")


def snapshot(profile: Path, output: Path) -> dict:
    """Copy the local GLM descriptor; the key becomes an unset env reference."""
    provider = load_json(profile / "models.json").get("providers", {}).get(NAME)
    if not provider or provider.get("baseUrl") != URL:
        raise RelayError("Local GLM provider missing or not on the reviewed loopback tunnel")
    if set(provider) - {"baseUrl", "api", "apiKey", "compat", "models"}:
        raise RelayError("Unknown GLM provider fields; review before snapshotting")
    candidates = [m for m in provider.get("models", []) if m.get("id") == MODEL]
    if len(candidates) != 1 or set(candidates[0]) - MODEL_FIELDS:
        raise RelayError("Expected GLM model descriptor missing or has unknown fields")
    write_json(
        output,
        {
            "providers": {
                NAME: {
                    "baseUrl": URL,
                    "api": provider["api"],
                    "apiKey": "$" + KEY_ENV,
                    "compat": provider.get("compat", {}),
                    "models": [copy.deepcopy(candidates[0])],
                }
            }
        },
    )
    from ..evidence import check_secrets

    check_secrets(output)
    return {
        "provider": NAME,
        "model": MODEL,
        "context_window": candidates[0].get("contextWindow"),
        "output": str(output),
        "model_called": False,
        "credentials_copied": False,
    }


class GlmProvider(Provider):
    name = NAME
    default_model = MODEL
    harness = True

    def secret_files(self) -> Mapping[str, str]:
        files = {DEFAULT_TOKEN_FILE: "GLM_GATEWAY_TOKEN"}
        if os.environ.get(TOKEN_FILE_ENV):
            files[os.environ[TOKEN_FILE_ENV]] = "GLM_GATEWAY_TOKEN"
        return files

    def acquire(
        self,
        stack: ExitStack,
        run: Path,
        private: Path,
        config: dict,
        resources: ProviderResources,
        on_refresh: Callable[[str, bool], None] | None,
    ) -> None:
        token = glm_token()
        route_model(run, NAME, BASE_PATH, api_key=PLACEHOLDER_KEY)
        resources.model_socket = private / "m.sock"
        host, port = TARGET
        stack.enter_context(ModelRelay(
            resources.model_socket, run / "logs/network.jsonl", host, COMPLETIONS_PATH,
            lambda: token, http_port=port,
        ))

    def snapshot(
        self, out: Path, *, profile_dir: Path | None, model: str | None, catalog: Path | None
    ) -> dict:
        if profile_dir is None:
            raise RelayError(f"--profile-dir is required for {NAME}")
        return snapshot(profile_dir, out)


PROVIDER = GlmProvider()
