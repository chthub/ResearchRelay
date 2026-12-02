"""Strict finite-JSON helpers and sandbox protocol checks (standard library)."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from ..common import RelayError


class ProtocolError(RelayError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def canonical(value: Any) -> bytes:
    finite_json(value)
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def clone(value: Any) -> Any:
    return json.loads(canonical(value))


def finite_json(value: Any) -> None:
    if value is None or type(value) in {str, bool, int}:
        return
    if type(value) is float and math.isfinite(value):
        return
    if isinstance(value, list):
        for item in value:
            finite_json(item)
        return
    if isinstance(value, dict) and all(type(key) is str for key in value):
        for item in value.values():
            finite_json(item)
        return
    raise ProtocolError("INVALID_JSON", "only finite JSON values with string keys are allowed")


def decode(data: bytes, *, limit: int = 65536) -> Any:
    if len(data) > limit:
        raise ProtocolError("FRAME_TOO_LARGE", "JSON exceeds the byte limit")

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ProtocolError("INVALID_JSON", "duplicate object key")
            result[key] = value
        return result

    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=pairs)
    except (ValueError, UnicodeError) as error:
        raise ProtocolError("INVALID_JSON", "invalid UTF-8 JSON") from error
    finite_json(value)
    return value
