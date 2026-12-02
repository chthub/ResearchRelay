"""Provider plugin interface and the resources a provider hands to one role instance."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Protocol
from urllib.parse import urlsplit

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
    secrets: dict[str, str] = field(default_factory=dict, repr=False)
    refresh: ProviderRefresh | None = field(default=None, repr=False)
    quota: Callable[[str], ProviderQuota | None] | None = field(default=None, repr=False)
    auth_file: Path | None = field(default=None, repr=False)
    covers: Callable[[Path, float, dict, Callable[[str, bool], None]], bool] | None = field(
        default=None, repr=False
    )


class Provider:
    """One model provider. Core code looks a provider up by name and uses only this class.

    harness: the role runner may use it (Pi role sandbox with provider-attempt accounting).
    proxied: the model endpoint is reached only through the logged internet proxy.
    accounts: runtime ``auth_file``/``auth_fallbacks`` name switchable billing accounts.
    sandbox_env: credential environment names the provider may pass into a role sandbox.
    """

    name: ClassVar[str]
    default_model: ClassVar[str | None] = None
    harness: ClassVar[bool] = False
    proxied: ClassVar[bool] = False
    accounts: ClassVar[bool] = False
    sandbox_env: ClassVar[frozenset[str]] = frozenset()

    def validate_role(self, role: str, config: dict) -> None:
        """Validate the effective role config offline, without credentials or model calls."""

    def secret_files(self) -> Mapping[str, str]:
        """Host credential files (path -> label) that evidence scans search for."""
        return {}

    def endpoint_hosts(self, config: dict, models: dict) -> list[str]:
        """Hosts the logged proxy must allow for model traffic."""
        return []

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
    if path.stat().st_mode & 0o077:
        raise RelayError(f"{label} file permissions are too broad")
    value = path.read_text().strip()
    if not value or "\n" in value:
        raise RelayError(f"{label} file must hold one nonempty line")
    return value


def snapshot_host(config: dict, models: dict, default_url: str = "") -> str:
    """Host of the configured model's baseUrl in the role's model descriptor."""
    data = models["providers"][config["provider"]]
    matching = [m for m in data.get("models", []) if m.get("id") == config["model"]]
    url = (matching[0].get("baseUrl") if matching else None) or data.get("baseUrl")
    host = urlsplit(url or default_url).hostname
    if not host:
        raise RelayError("Proxied model endpoint needs a baseUrl host for network_allowlist")
    return host
