"""In-sandbox forwarder: loopback TCP ports to host Unix sockets. Stdlib only.

Usage: netfwd.py READY_FILE [PORT=SOCKET ...]; default 3128=/run/relay-proxy.sock.
"""

from __future__ import annotations

import socket
import sys
import threading
from pathlib import Path

DEFAULT = {3128: "/run/relay-proxy.sock"}


def pipe(source: socket.socket, sink: socket.socket) -> None:
    try:
        while chunk := source.recv(65536):
            sink.sendall(chunk)
    except OSError:
        pass
    finally:
        try:
            sink.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def serve(client: socket.socket, target: str) -> None:
    with client, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as upstream:
        try:
            upstream.connect(target)
        except OSError:
            return
        back = threading.Thread(target=pipe, args=(upstream, client), daemon=True)
        back.start()
        pipe(client, upstream)
        back.join()


def accept_loop(server: socket.socket, target: str) -> None:
    while True:
        client, _ = server.accept()
        threading.Thread(target=serve, args=(client, target), daemon=True).start()


def main() -> int:
    pairs = dict(DEFAULT)
    if len(sys.argv) > 2:
        pairs = {int(port): target for port, target in (a.split("=", 1) for a in sys.argv[2:])}
    # Bind every port before signalling readiness.
    servers = {port: socket.create_server(("127.0.0.1", port)) for port in pairs}
    threads = [
        threading.Thread(target=accept_loop, args=(servers[port], target), daemon=True)
        for port, target in pairs.items()
    ]
    for thread in threads:
        thread.start()
    Path(sys.argv[1]).write_text("ready")
    for thread in threads:
        thread.join()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
