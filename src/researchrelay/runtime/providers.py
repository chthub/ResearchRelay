"""Per-instance provider resources: logged proxy plus whatever the named provider acquires.

Provider specifics (credentials, endpoint relays, account handling) live in
``researchrelay.providers``; this module only looks the provider up by name.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .. import providers
from ..common import RelayError
from ..netproxy import LoggedProxy
from ..providers import ProviderQuota, ProviderRefresh, ProviderResources

__all__ = [
    "ProviderQuota",
    "ProviderRefresh",
    "ProviderResources",
    "provider_runtime",
]


@contextmanager
def provider_runtime(
    run: Path,
    config: dict,
    *,
    on_refresh: Callable[[str, bool], None] | None = None,
) -> Iterator[ProviderResources]:
    """Acquire isolated sockets and unwind even on partial startup."""
    provider = providers.find(config["provider"])
    if provider is None:
        raise RelayError(f"Provider {config['provider']} is not registered")
    resources = ProviderResources()
    try:
        with ExitStack() as stack:
            private = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="relaybox-")))
            if config["network"] == "logged_proxy":
                resources.proxy_socket = private / "p.sock"
                allowlist = config.get("network_allowlist")
                stack.enter_context(
                    LoggedProxy(resources.proxy_socket, run / "logs/network.jsonl", allowlist)
                )
            provider.acquire(stack, run, private, config, resources, on_refresh)
            yield resources
    finally:
        resources.refresh = None
