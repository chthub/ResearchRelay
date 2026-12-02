"""Secret scanning and redaction for archived run files; never upload or invoke models.

Known secret values come from the environment, the registered providers' credential files,
and caller-named extra files. Pattern checks catch common token shapes.
Task bundles build their own evidence packages on top of these functions.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import zipfile
from collections.abc import Mapping
from itertools import chain
from pathlib import Path

from . import providers
from .common import RelayError, sha256

PATTERNS = [
    re.compile(rb"sk-[A-Za-z0-9_-]{24,}"),
    re.compile(rb"eyJ[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}"),
    re.compile(rb"(?:X-Amz-Signature|X-Goog-Signature|[?&]sig)=[A-Za-z0-9%_-]{16,}"),
]
# Provider-encrypted reasoning (OpenAI thinkingSignature, a JSON string holding base64) can
# contain "sk-..." by chance; pattern checks skip it, known secret values are searched everywhere.
OPAQUE_FIELDS = re.compile(rb'"(thinkingSignature)"\s*:\s*"(?:[^"\\]|\\.)*"')
# Pi streaming updates only repeat each message while it streams; archives drop them.
DROPPED_EVENTS = {"message_update"}


def secret_files(
    extra_files: Mapping[str, str] | None = None, *, config: dict | None = None
) -> dict[str, str]:
    """Credential files (path -> label): registered providers' plus the caller's extras."""
    return {**providers.secret_files(config), **(extra_files or {})}


def named_secrets(
    extra_files: Mapping[str, str] | None = None, *, config: dict | None = None
) -> list[tuple[str, bytes]]:
    """(label, value) of secrets in the environment and the known secret files."""
    found = [
        (name, value.encode())
        for name, value in os.environ.items()
        if any(term in name.upper() for term in ("TOKEN", "API_KEY", "SECRET")) and len(value) >= 12
    ]
    for name, label in secret_files(extra_files, config=config).items():
        try:
            value = Path(name).expanduser().read_text().strip()
        except (OSError, UnicodeError):
            continue
        if label != "PI_OAUTH":
            if len(value) >= 12:
                found.append((label, value.encode()))
            continue
        try:
            logins = json.loads(value)
        except ValueError:
            continue
        if not isinstance(logins, dict):
            continue
        for provider, entry in logins.items():
            for field in ("access", "refresh"):
                token = entry.get(field) if isinstance(entry, dict) else None
                if isinstance(token, str) and len(token) >= 12:
                    prefix = provider.upper().replace("-", "_")
                    found.append((f"{label}_{prefix}_{field.upper()}", token.encode()))
    return found


def known_secrets(
    extra_files: Mapping[str, str] | None = None, *, config: dict | None = None
) -> list[bytes]:
    return [value for _, value in named_secrets(extra_files, config=config)]


class Redactor:
    """Replace known secret values with <REDACTED:label> and count replacements per file."""

    def __init__(self, secrets: list[tuple[str, bytes]]):
        self.secrets = sorted(secrets, key=lambda item: -len(item[1]))
        self.counts: dict[str, dict[str, int]] = {}

    def apply(self, data: bytes, where: str) -> bytes:
        for label, value in self.secrets:
            if n := data.count(value):
                data = data.replace(value, f"<REDACTED:{label}>".encode())
                file_counts = self.counts.setdefault(where, {})
                file_counts[label] = file_counts.get(label, 0) + n
        return data


def check_secrets(
    path: Path, extra_files: Mapping[str, str] | None = None, *, config: dict | None = None
) -> None:
    known = known_secrets(extra_files, config=config)

    def scan(handle) -> None:
        # Whole lines per chunk: secrets and patterns never span a newline, and an opaque field
        # is always seen with its key.
        chunk: list[bytes] = []
        size = 0
        for line in chain(handle, (b"",)):
            chunk.append(line)
            size += len(line)
            if size < 1024 * 1024 and line:
                continue
            data = b"".join(chunk)
            chunk, size = [], 0
            masked = OPAQUE_FIELDS.sub(rb'"\1":""', data)
            if any(value in data for value in known) or any(p.search(masked) for p in PATTERNS):
                raise RelayError(
                    f"Potential secret in {path.name}; archive blocked, log unmodified"
                )

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for item in archive.infolist():
                if not item.is_dir():
                    with archive.open(item) as handle:
                        scan(handle)
    elif _is_gzip(path):
        with gzip.open(path, "rb") as handle:
            scan(handle)
    else:
        with path.open("rb") as handle:
            scan(handle)


def _is_gzip(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(2) == b"\x1f\x8b"


def filter_trajectory(source: Path, target: Path, redactor: Redactor | None = None) -> dict:
    """Gzip `source` without DROPPED_EVENTS; lines that are not JSON objects are kept."""
    kept = dropped = 0
    with source.open("rb") as reader, gzip.open(target, "xb") as writer:
        for line in reader:
            try:
                event = json.loads(line)
            except ValueError:
                event = None
            if isinstance(event, dict) and event.get("type") in DROPPED_EVENTS:
                dropped += 1
                continue
            writer.write(redactor.apply(line, target.name) if redactor else line)
            kept += 1
    return {
        "source": source.name,
        "source_sha256": sha256(source),
        "source_bytes": source.stat().st_size,
        "dropped_event_types": sorted(DROPPED_EVENTS),
        "records_kept": kept,
        "records_dropped": dropped,
    }
