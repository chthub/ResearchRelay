"""Strict finite-JSON helpers and the sandbox principal record (standard library).

The small validator implements only the schema vocabulary used here. Scientific
meaning, file existence and actual hash verification are not JSON-schema facts.
"""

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


def obj(properties: dict, required: list[str] | None = None) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": False,
    }


ID = {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_.:-]{0,127}$", "maxLength": 128}
HASH = {"type": "string", "pattern": "^[0-9a-f]{64}$", "maxLength": 64}
POS = {"type": "integer", "minimum": 1, "maximum": 2**31 - 1}
REF = obj({"id": ID, "sha256": HASH})
ROLES = ["planner", "worker", "experiment_reviewer", "finish_reviewer"]
PRINCIPAL = obj(
    {"run_id": ID, "instance_id": ID, "role": {"enum": ROLES}, "assignment_id": ID, "epoch": POS}
)


def validate(value: Any, schema: dict, path: str = "$") -> None:
    finite_json(value)
    for keyword in ("oneOf", "anyOf"):
        if keyword in schema:
            passed = 0
            for branch in schema[keyword]:
                try:
                    validate(value, branch, path)
                    passed += 1
                except ProtocolError:
                    pass
            if passed < 1 or (keyword == "oneOf" and passed != 1):
                raise ProtocolError("SCHEMA", f"{path}: no unique permitted shape")
            return
    if "const" in schema and (type(value) is not type(schema["const"]) or value != schema["const"]):
        raise ProtocolError("SCHEMA", f"{path}: wrong constant")
    if "enum" in schema and value not in schema["enum"]:
        raise ProtocolError("SCHEMA", f"{path}: value outside enum")
    types = {
        "object": dict,
        "array": list,
        "string": str,
        "boolean": bool,
        "integer": int,
        "null": type(None),
    }
    kind = schema.get("type")
    if kind == "number":
        okay = type(value) in {int, float}
    else:
        okay = kind is None or type(value) is types[kind]
    if not okay:
        raise ProtocolError("SCHEMA", f"{path}: wrong type")
    if kind == "object":
        if not set(schema.get("required", [])) <= set(value):
            raise ProtocolError("SCHEMA", f"{path}: missing required fields")
        extra = set(value) - set(schema.get("properties", {}))
        additional = schema.get("additionalProperties", True)
        if extra and additional is False:
            raise ProtocolError("SCHEMA", f"{path}: unknown fields {sorted(extra)}")
        for key, item in value.items():
            rule = schema.get("properties", {}).get(key, additional)
            if isinstance(rule, dict):
                validate(item, rule, f"{path}.{key}")
    if kind == "array":
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", math.inf):
            raise ProtocolError("SCHEMA", f"{path}: invalid array length")
        if schema.get("uniqueItems") and len({canonical(item) for item in value}) != len(value):
            raise ProtocolError("SCHEMA", f"{path}: duplicate items")
        for index, item in enumerate(value):
            validate(item, schema["items"], f"{path}[{index}]")
    if kind == "string":
        if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", math.inf):
            raise ProtocolError("SCHEMA", f"{path}: invalid string length")
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            raise ProtocolError("SCHEMA", f"{path}: invalid identifier/hash")
    if kind in {"integer", "number"}:
        if value < schema.get("minimum", -math.inf) or value > schema.get("maximum", math.inf):
            raise ProtocolError("SCHEMA", f"{path}: outside numeric range")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            raise ProtocolError("SCHEMA", f"{path}: below exclusive bound")


@dataclass(frozen=True)
class Principal:
    run_id: str
    instance_id: str
    role: str
    assignment_id: str
    epoch: int

    @classmethod
    def parse(cls, value: dict) -> Principal:
        validate(value, PRINCIPAL)
        return cls(**value)

    def to_dict(self) -> dict:
        return dict(
            run_id=self.run_id,
            instance_id=self.instance_id,
            role=self.role,
            assignment_id=self.assignment_id,
            epoch=self.epoch,
        )
