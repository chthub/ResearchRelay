import json
import socket
import socketserver
import threading

import pytest

from researchrelay import netproxy


@pytest.mark.parametrize(
    "host,allowlist,allowed",
    [
        ("example.org", None, True),
        ("example.org", [], False),
        ("example.org", ["example.org"], True),
        ("EXAMPLE.ORG.", ["example.org"], True),
        ("x.example.org", [".example.org"], True),
        ("example.org", [".example.org"], False),
        ("notexample.org", [".example.org"], False),
        ("example.org.evil.org", ["example.org"], False),
    ],
)
def test_host_matching(host, allowlist, allowed):
    assert netproxy.host_allowed(host, allowlist) is allowed


def test_allowlist_blocks_before_dns_and_logs(tmp_path, monkeypatch):
    calls = []

    def no_dns(host, port):
        calls.append(host)
        raise AssertionError("blocked request reached resolver")

    monkeypatch.setattr(netproxy, "public_address", no_dns)
    sock = tmp_path / "p.sock"
    log = tmp_path / "network.jsonl"
    with netproxy.LoggedProxy(sock, log, ["allowed.org"]):
        for request in (
            b"CONNECT forbidden.org:443 HTTP/1.1\r\n\r\n",
            b"GET http://user:password@forbidden.org/a?token=synthetic HTTP/1.1\r\n\r\n",
        ):
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(3)
                client.connect(str(sock))
                client.sendall(request)
                assert b"403 Forbidden" in client.recv(4096)
                while client.recv(4096):
                    pass
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(records) == 2 and all(r["status"] == "blocked" for r in records)
    assert [r["url"] for r in records] == ["https://forbidden.org:443", "http://forbidden.org:80/a"]
    assert calls == []


def test_allowed_http_reaches_local_fake_upstream(tmp_path, monkeypatch):
    requests = []

    class Upstream(socketserver.BaseRequestHandler):
        def handle(self):
            requests.append(self.request.recv(4096).split(b"\r\n", 2)[:2])
            self.request.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK")

    with socketserver.TCPServer(("127.0.0.1", 0), Upstream) as upstream:
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        monkeypatch.setattr(
            netproxy, "public_address", lambda h, p: (socket.AF_INET, upstream.server_address)
        )
        sock, log = tmp_path / "proxy", tmp_path / "log"
        with netproxy.LoggedProxy(sock, log, ["allowed.org"]):
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(3)
                client.connect(str(sock))
                client.sendall(
                    b"GET http://user:password@allowed.org:8080/a?token=synthetic#fragment"
                    b" HTTP/1.1\r\nHost: allowed.org:8080\r\n\r\n"
                )
                client.shutdown(socket.SHUT_WR)
                chunks = []
                while block := client.recv(4096):
                    chunks.append(block)
                assert b"200 OK" in b"".join(chunks)
        upstream.shutdown()
    assert requests == [[b"GET /a?token=synthetic HTTP/1.1", b"Host: allowed.org:8080"]]
    record = json.loads(log.read_text())
    assert record["status"] == "ok"
    assert (record["host"], record["port"], record["url"]) == (
        "allowed.org",
        8080,
        "http://allowed.org:8080/a",
    )
