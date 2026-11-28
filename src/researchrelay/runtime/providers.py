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
from ..common import RelayError, load_json
from ..netproxy import LoggedProxy
from ..providers import ProviderQuota, ProviderRefresh, ProviderResources

__all__ = [
    "ProviderQuota",
    "ProviderRefresh",
    "ProviderResources",
    "network_hosts",
    "provider_runtime",
]


def network_hosts(config: dict, models: dict) -> list[str] | None:
    """None preserves unrestricted public egress; [] explicitly permits model traffic only."""
    if "network_allowlist" not in config:
        return None
    hosts = list(config["network_allowlist"])
    for host in providers.get(config["provider"]).endpoint_hosts(config, models):
        if host not in hosts:
            hosts.append(host)
    return hosts


@contextmanager
def provider_runtime(
    run: Path,
    config: dict,
    *,
    on_refresh: Callable[[str, bool], None] | None = None,
) -> Iterator[ProviderResources]:
    """Acquire isolated sockets/credentials and unwind even on partial startup.

    Each instance needs its own run/pi-home/logs. Clearing secrets releases this
    mapping, not a guarantee of zeroizing Python strings or the child's memory.
    """
    provider = providers.find(config["provider"])
    if provider is None:
        raise RelayError(f"Provider {config['provider']} is not registered")
    if provider.proxied and config["network"] != "logged_proxy":
        raise RelayError(f"{config['provider']} reaches its endpoint only through the logged proxy")
    resources = ProviderResources()
    try:
        with ExitStack() as stack:
            private = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="relaybox-")))
            if config["network"] == "logged_proxy":
                resources.proxy_socket = private / "p.sock"
                allowlist = network_hosts(config, load_json(run / "pi-home/models.json"))
                stack.enter_context(
                    LoggedProxy(resources.proxy_socket, run / "logs/network.jsonl", allowlist)
                )
            provider.acquire(stack, run, private, config, resources, on_refresh)
            yield resources
    finally:
        resources.secrets.clear()
        resources.refresh = None
