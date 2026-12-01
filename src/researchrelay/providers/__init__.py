"""Model provider plugins. Core code finds a provider by its name and uses its interface.

Each provider lives in its own module and owns its credentials, endpoint relay, account
handling and model snapshot. Register another provider with ``register(MyProvider())``.
"""

from __future__ import annotations

from collections.abc import Mapping

from ..common import RelayError
from .base import (
    MODEL_FIELDS,
    Provider,
    ProviderQuota,
    ProviderRefresh,
    ProviderResources,
)

_REGISTRY: dict[str, Provider] = {}


def register(provider: Provider) -> Provider:
    _REGISTRY[provider.name] = provider
    return provider


def find(name: object) -> Provider | None:
    return _REGISTRY.get(name) if isinstance(name, str) else None


def get(name: object) -> Provider:
    provider = find(name)
    if provider is None:
        raise RelayError(f"Unknown provider: {name}")
    return provider


def names() -> list[str]:
    return sorted(_REGISTRY)


def sandbox_env_names() -> frozenset[str]:
    """Credential variables any harness provider may pass into a role sandbox."""
    return frozenset().union(*(p.sandbox_env for p in _REGISTRY.values() if p.harness))


def secret_files() -> Mapping[str, str]:
    """Host credential files (path -> label) of every registered provider."""
    result: dict[str, str] = {}
    for provider in _REGISTRY.values():
        result.update(provider.secret_files())
    return result


def _register_builtins() -> None:
    from . import claude, codex, deepseek, glm

    for module in (codex, glm, deepseek, claude):
        register(module.PROVIDER)


_register_builtins()

__all__ = [
    "MODEL_FIELDS",
    "Provider",
    "ProviderQuota",
    "ProviderRefresh",
    "ProviderResources",
    "find",
    "get",
    "names",
    "register",
    "sandbox_env_names",
    "secret_files",
]
