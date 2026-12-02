"""Small, deterministic file utilities. Never serialize credentials."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_NETWORK_LOG_LOCK = threading.Lock()


def record_network(log_path: Path, entry: dict) -> None:
    """Append a network record; model relays share the role's proxy log."""
    with _NETWORK_LOG_LOCK, log_path.open("a") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


class RelayError(ValueError):
    """Expected user-facing error, safe to print."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any, *, exclusive: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | (os.O_EXCL if exclusive else os.O_TRUNC)
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(json_bytes(value))


def require_new(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise RelayError(f"Refusing to overwrite: {path}")


def inside(root: Path, name: str) -> Path:
    result = (root / name).resolve()
    if not result.is_relative_to(root.resolve()):
        raise RelayError("Path escapes its allowed directory")
    return result
