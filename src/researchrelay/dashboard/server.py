"""HTTP routes. Binds to localhost only and answers GET requests only."""

from __future__ import annotations

import json
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .model import run as views
from .model.facts import role_directory
from .model.graph import graph_view
from .page import render_page
from .registry import duplicate_run_name

INSTANCE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")
SESSION_RE = re.compile(r"^[\w.:+-]{1,200}\.jsonl$")
RUN_VIEWS = {
    "/api/run/summary": views.summary,
    "/api/run/timeline": views.timeline,
    "/api/run/config": views.config_view,
    "/api/run/instances": views.instances_view,
}


def finite(value: Any) -> Any:
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value


class Handler(BaseHTTPRequestHandler):
    server_version = "dashboard"
    registry: Any = None
    profiles: Any = None

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send(self, status: int, body: bytes, kind: str, etag: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if etag:
            self.send_header("ETag", f'"{etag}"')
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: Any, status: int = 200, etag: str | None = None) -> None:
        body = json.dumps(finite(data), ensure_ascii=False, allow_nan=False).encode()
        self._send(status, body, "application/json; charset=utf-8", etag)

    def _error(self, status: int, text: str) -> None:
        self._json({"error": text}, int(status))

    def _unchanged(self, run) -> str | None:
        """Return the current tag, or None once a 304 has been sent."""
        tag = run.etag()
        if self.headers.get("If-None-Match") == f'"{tag}"':
            self._send(304, b"", "application/json")
            return None
        return tag

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            self._route(url.path, query)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except views.NotFound as error:
            self._error(HTTPStatus.NOT_FOUND, str(error))
        except ValueError as error:
            self._error(HTTPStatus.BAD_REQUEST, str(error))
        except Exception as error:  # the page shows the reason instead of a dropped connection
            try:
                self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(error).__name__}: {error}")
            except OSError:
                pass

    def _route(self, path: str, query: dict) -> None:
        if path == "/favicon.ico":
            self._send(HTTPStatus.NO_CONTENT, b"", "image/x-icon")
            return
        if path in {"/", "/index.html"}:
            self._send(200, render_page().encode(), "text/html; charset=utf-8")
            return
        if path == "/api/runs":
            runs = self.registry.scan()
            names: dict[str, list[Path]] = {}
            for run in runs:
                for segment in run.segments or (run,):
                    names.setdefault(segment.name, []).append(segment.path)
            cards = []
            for run in runs:
                paths = names[run.name]
                cards.append(
                    {
                        "name": run.name,
                        "path": str(run.path),
                        "error": duplicate_run_name(run.name, paths),
                    }
                    if len(paths) > 1
                    else views.card(run, self.profiles)
                )
            self._json(sorted(cards, key=lambda c: c.get("mtime") or 0, reverse=True))
            return
        run = self.registry.get(query.get("run", ""), segment=query.get("segment") == "1")
        if run is None:
            self._error(HTTPStatus.NOT_FOUND, "unknown run")
            return
        if path in RUN_VIEWS:
            rev = self._unchanged(run)
            if rev is not None:
                data = RUN_VIEWS[path](run, self.profiles)
                # If the run changed during the read, let the next poll fetch again.
                self._json(data, etag=rev if run.etag() == rev else None)
            return
        if path == "/api/run/experiment":
            self._json(views.experiment_detail(run, self.profiles, int(query.get("n", ""))))
            return
        if path == "/api/run/graph":
            # The file is written at closeout, after the run's own files stop changing: no ETag.
            self._json(graph_view(run))
            return
        if path == "/api/run/usage":
            self._json(views.usage_view(run))
            return
        if path == "/api/events":
            before = query.get("before")
            hide = set(filter(None, query.get("hide", "").split(",")))
            page = run.events.page(
                int(before) if before else None, int(query.get("limit", "100")), hide
            )
            self._json(page)
            return
        if path == "/api/event":
            try:
                self._json(run.events.detail(int(query.get("seq", "0"))))
            except IndexError:
                self._error(HTTPStatus.NOT_FOUND, "unknown event")
            return
        if path == "/api/run/paths":
            self._json(views.paths_view(run, query))
            return
        inst = query.get("inst", "")
        if not INSTANCE_RE.match(inst):
            self._error(HTTPStatus.NOT_FOUND, "unknown instance")
            return
        base = role_directory(run, inst)
        if not base.is_dir():
            self._error(HTTPStatus.NOT_FOUND, "unknown instance")
            return
        name = query.get("file")
        if name is not None and not SESSION_RE.match(name):
            self._error(HTTPStatus.BAD_REQUEST, "bad session name")
            return
        if path == "/api/session":
            self._json(views.session_view(run, inst, name, max(0, int(query.get("from", "0")))))
            return
        if path == "/api/prompt":
            self._json(views.prompt_view(run, inst, base))
            return
        if path == "/api/full":
            found = next((p for p in run.session_files(inst) if p.name == name), None)
            if found is None:
                self._error(HTTPStatus.NOT_FOUND, "unknown session")
                return
            block = query.get("block")
            text = run.session(found).full_text(
                int(query["i"]), int(block) if block not in (None, "") else None
            )
            self._json({"text": text})
            return
        self._error(HTTPStatus.NOT_FOUND, "not found")
