"""Provider plugin interface and the resources a provider hands to one role instance."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from threading import Condition
from typing import ClassVar

from ..common import RelayError, load_json, write_json

# Pi model descriptor fields a snapshot may copy.
MODEL_FIELDS = {
    "id",
    "name",
    "api",
    "baseUrl",
    "reasoning",
    "input",
    "cost",
    "contextWindow",
    "maxTokens",
    "compat",
    "inputLimits",
    "thinkingLevelMap",
    "type",
    "promptCache",
}


def snapshot_catalog_model(
    catalog: Path,
    output: Path,
    model_id: str,
    provider: str,
    api: str,
    url: str,
    key_env: str,
    *,
    label: str,
    missing_model: str,
) -> dict:
    entries = load_json(catalog).get(api, {}).values()
    candidates = [m for m in entries if m.get("id") == model_id and m.get("type") == "chat"]
    if len(candidates) != 1:
        raise RelayError(missing_model)
    model = candidates[0].copy()
    if model.pop("provider", None) != provider or set(model) - MODEL_FIELDS:
        raise RelayError(f"Unexpected {label} model descriptor; review before snapshotting")
    if model.get("baseUrl") != url or model.get("api") != api:
        raise RelayError(f"{label} model is not on the reviewed public endpoint")
    descriptor = {
        "baseUrl": url,
        "api": api,
        "apiKey": "$" + key_env,
        "models": [model],
    }
    write_json(output, {"providers": {provider: descriptor}})
    return {
        "provider": provider,
        "model": model_id,
        "context_window": model.get("contextWindow"),
        "max_tokens": model.get("maxTokens"),
        "output": str(output),
        "model_called": False,
        "credentials_copied": False,
    }


@dataclass
class ProviderResources:
    """Sockets and opaque provider state for one role instance."""

    proxy_socket: Path | None = None
    model_socket: Path | None = None
    recovery: object | None = field(default=None, repr=False)
    # Called with the model ID and USD total from a completed Pi call entry.
    on_call: Callable[[str, float], None] = field(default=lambda model, usd: None, repr=False)


@dataclass(frozen=True)
class Restart:
    note: str
    # Called with the new instance ID, or None if relaunch failed.
    finished: Callable[[str | None], None] | None = None


class RecoveryError(RelayError):
    """The role cannot recover from the provider failure."""


class ProviderRun:
    """Optional recovery policy shared across launches of this provider in one run."""

    def configure(self, config: dict) -> None:
        """Apply the run's current provider settings to a launch's effective config."""

    def restart_note(self, resources: ProviderResources) -> str | None:
        """Return a note if this instance has become stale before a prompt."""
        return None

    def after_prompt(
        self, resources: ProviderResources, error: str | None, deadline: float,
        fields: dict, retries: set[str],
    ) -> Restart | None:
        """Handle provider failures, including any waits, then request a restart or finish."""
        return None

    def quota_stats(self) -> dict:
        return {}

    def token_refreshed(self, account: str, success: bool) -> None:
        """Record a host-side refresh performed during provider acquisition."""


class Provider:
    """One model provider. Core code looks a provider up by name and uses only this class."""

    name: ClassVar[str]

    def start_run(
        self, config: dict, runtime_env: Path, node_modules: Path,
        condition: Condition, closed: Callable[[], bool], record: Callable[..., None],
    ) -> ProviderRun:
        return ProviderRun()

    def normalize_role_paths(self, config: dict, absolute: Callable[[str], Path]) -> None:
        """Normalize provider-owned paths in the raw runtime config."""

    def validate_role(self, role: str, config: dict) -> None:
        """Validate the effective role config offline, without credentials or model calls."""

    def secret_files(self, config: dict | None = None) -> Mapping[str, str]:
        """Host credential files (path -> label) that evidence scans search for."""
        return {}

    def builtin_model(self, node_modules: Path, model_id: str) -> dict | None:
        """Return built-in Pi model metadata when the provider supplies it."""
        return None

    def acquire(
        self,
        stack: ExitStack,
        run: Path,
        private: Path,
        config: dict,
        resources: ProviderResources,
        on_refresh: Callable[[str, bool], None] | None,
    ) -> None:
        """Fill ``resources``; register every cleanup on ``stack`` before acquiring it."""

    def snapshot(
        self, out: Path, *, profile_dir: Path | None, model: str | None, catalog: Path | None
    ) -> dict:
        raise RelayError(f"Provider {self.name} has no model snapshot")


def secret_line(variable: str, default: str, label: str) -> str:
    """One private, one-line credential file named by ``variable`` (else ``default``)."""
    path = Path(os.environ.get(variable, default)).expanduser()
    value = path.read_text().strip()
    if not value or "\n" in value:
        raise RelayError(f"{label} file must hold one nonempty line")
    return value
