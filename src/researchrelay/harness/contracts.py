"""Strict finite-JSON helpers and sandbox protocol checks (standard library)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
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


def _fields(value: Any, fields: set[str]) -> None:
    finite_json(value)
    if type(value) is not dict:
        raise ProtocolError("SCHEMA", "$: wrong type")
    if not fields <= value.keys():
        raise ProtocolError("SCHEMA", "$: missing required fields")
    extra = value.keys() - fields
    if extra:
        raise ProtocolError("SCHEMA", f"$: unknown fields {sorted(extra)}")


def _identifier(value: Any, path: str, pattern: str, max_length: int) -> None:
    if type(value) is not str:
        raise ProtocolError("SCHEMA", f"{path}: wrong type")
    if len(value) > max_length:
        raise ProtocolError("SCHEMA", f"{path}: invalid string length")
    if re.search(pattern, value) is None:
        raise ProtocolError("SCHEMA", f"{path}: invalid identifier/hash")


def validate_id(value: Any, path: str = "$") -> None:
    finite_json(value)
    _identifier(value, path, r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$", 128)


def validate_ref(value: Any) -> None:
    _fields(value, {"id", "sha256"})
    for key, item in value.items():
        if key == "id":
            validate_id(item, "$.id")
        else:
            _identifier(item, "$.sha256", r"^[0-9a-f]{64}$", 64)


@dataclass(frozen=True)
class Principal:
    run_id: str
    instance_id: str
    role: str
    assignment_id: str
    epoch: int

    @classmethod
    def parse(cls, value: dict) -> Principal:
        _fields(value, {"run_id", "instance_id", "role", "assignment_id", "epoch"})
        for key, item in value.items():
            if key == "role":
                if item not in ("planner", "worker", "experiment_reviewer", "finish_reviewer"):
                    raise ProtocolError("SCHEMA", "$.role: value outside enum")
            elif key == "epoch":
                if type(item) is not int:
                    raise ProtocolError("SCHEMA", "$.epoch: wrong type")
                if not 1 <= item <= 2**31 - 1:
                    raise ProtocolError("SCHEMA", "$.epoch: outside numeric range")
            else:
                validate_id(item, f"$.{key}")
        return cls(**value)

    def to_dict(self) -> dict:
        return dict(
            run_id=self.run_id,
            instance_id=self.instance_id,
            role=self.role,
            assignment_id=self.assignment_id,
            epoch=self.epoch,
        )
