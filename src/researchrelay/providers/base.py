"""Provider plugin interface and the resources a provider hands to one role instance."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Protocol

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


@dataclass(frozen=True)
class ProviderQuota:
    reset_seconds: float | None = None


class ProviderRefresh(Protocol):
    """A provider decides which failures and host-side resources are reloadable."""

    failure_message: str

    def matches(self, error: str) -> bool: ...

    def reload(self, deadline: float) -> bool: ...


@dataclass
class ProviderResources:
    """What one role instance received; the role runner uses only these fields.

    ``quota``, ``auth_file`` and ``covers`` are set together by providers with switchable
    billing accounts: ``covers(auth_file, deadline, config, on_refresh)`` says whether that
    account can serve the run until ``deadline``.
    """

    proxy_socket: Path | None = None
    model_socket: Path | None = None
    # Called with the model ID and USD total from a completed Pi call entry.
    on_call: Callable[[str, float], None] = field(default=lambda model, usd: None, repr=False)
    refresh: ProviderRefresh | None = field(default=None, repr=False)
    quota: Callable[[str], ProviderQuota | None] | None = field(default=None, repr=False)
    auth_file: Path | None = field(default=None, repr=False)
    covers: Callable[[Path, float, dict, Callable[[str, bool], None]], bool] | None = field(
        default=None, repr=False
    )


class Provider:
    """One model provider. Core code looks a provider up by name and uses only this class.

    accounts: runtime ``auth_file``/``auth_fallbacks`` name switchable billing accounts.
    """

    name: ClassVar[str]
    accounts: ClassVar[bool] = False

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
