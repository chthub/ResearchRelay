"""Pure T1 local-validation score transform; no data, scorer or provider execution.

The historical rescore formula is retained, including zero diagnostic skill for
missing/nonfinite metrics. Such results have no comparison headline. This module
never samples data or imports a scorer. Protocol refs bind all explicit rules and
all supplied panel/scorer identity metadata, not an official evaluation receipt.
"""

from __future__ import annotations

import math
import re
from typing import Any

from researchrelay.harness.contracts import ProtocolError, canonical, clone, digest

NAME = "local_validation_headline_v1"
METRICS = ("de_score", "de_direction", "mmd_u", "variogram")
WEIGHTS: dict[str, float] = dict(zip(METRICS, (0.25, 0.25, 0.30, 0.20), strict=True))
DIRECTIONS = dict(zip(METRICS, ("higher", "higher", "lower", "lower"), strict=True))
_PANEL_FIELDS = {
    "key",
    "task",
    "anchors",
    "weights",
    "label",
    "setting",
    "split",
    "target_ko",
    "public",
    "n_genes",
    "genes_file",
    "genes_sha256",
    "min_cells",
    "max_cells",
    "needs_coords",
    "obs_required",
    "obsm_required",
    "floor_model",
    "ref_cells",
    "truth_cells",
}
_BODY_FIELDS = {
    "schema_version",
    "name",
    "panel_record",
    "scorer_identity",
    "metric_order",
    "metrics",
    "sampling",
    "transform",
    "comparison",
}


def _fail(message: str) -> None:
    raise ProtocolError("VALIDATION_PROTOCOL", message)


def _keys(value: Any, required: set[str], allowed: set[str] | None = None) -> None:
    if (
        not isinstance(value, dict)
        or not required.issubset(value)
        or not set(value).issubset(required if allowed is None else allowed)
    ):
        _fail("unknown or missing protocol fields")


def _bounded(value: Any, maximum: int) -> None:
    """Bound opaque JSON identities without silently ignoring caller metadata."""
    stack = [(value, 0)]
    spent = 0
    while stack:
        item, depth = stack.pop()
        spent += 1
        if type(item) is str:
            spent += len(item)
        elif type(item) is int:
            spent += item.bit_length() // 3
        if spent > maximum:
            _fail("protocol JSON exceeds structural allowance")
        if depth > 16:
            _fail("protocol JSON nesting exceeds allowance")
        if isinstance(item, dict):
            if len(item) > 256 or any(type(k) is not str or len(k) > 512 for k in item):
                _fail("protocol object exceeds allowance")
            spent += sum(len(k) for k in item)
            stack.extend((v, depth + 1) for v in item.values())
        elif isinstance(item, list):
            if len(item) > 256:
                _fail("protocol array exceeds allowance")
            stack.extend((v, depth + 1) for v in item)
        elif type(item) is str and len(item) > 8192:
            _fail("protocol text exceeds allowance")
    try:
        encoded = canonical(value)
    except (ProtocolError, ValueError, OverflowError, RecursionError):
        _fail("protocol must contain bounded finite JSON")
        return
    if len(encoded) > maximum:
        _fail("protocol JSON exceeds byte allowance")


def _number(value: Any) -> float:
    if type(value) not in {int, float}:
        _fail("anchor/weight must be a finite number, not bool or text")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        _fail("anchor/weight is outside the finite float range")
        return 0.0
    if not math.isfinite(number):
        _fail("anchor/weight must be finite")
    return number


def _panel(value: dict) -> dict:
    _bounded(value, 65536)
    _keys(value, {"key", "task", "anchors"}, _PANEL_FIELDS)
    if value["key"] != "T1:val" or value["task"] != "T1":
        _fail("this protocol supports only the explicit T1:val panel")
    _keys(value["anchors"], set(METRICS))
    for metric in METRICS:
        anchor = value["anchors"][metric]
        _keys(anchor, {"floor", "ceiling"})
        floor, ceiling = _number(anchor["floor"]), _number(anchor["ceiling"])
        span = ceiling - floor if DIRECTIONS[metric] == "higher" else floor - ceiling
        if not math.isfinite(span) or span <= 0:
            _fail("anchor span is degenerate or contradicts the metric direction")
    if "weights" in value:
        _keys(value["weights"], set(METRICS))
        if any(_number(value["weights"][m]) != WEIGHTS[m] for m in METRICS):
            _fail("T1 v1 requires the exact four fixed weights")
    for key in ("n_genes", "min_cells", "max_cells", "ref_cells", "truth_cells"):
        if key in value and (type(value[key]) is not int or not 0 < value[key] <= 2**31 - 1):
            _fail("panel count must be a positive bounded integer")
    if "min_cells" in value and "max_cells" in value:
        if value["min_cells"] > value["max_cells"]:
            _fail("panel cell bounds are reversed")
    for key in ("public", "needs_coords"):
        if key in value and type(value[key]) is not bool:
            _fail("panel flag must be boolean")
    if value.get("needs_coords", False):
        _fail("T1 validation does not use coordinate metrics")
    for key in ("setting", "target_ko"):
        if value.get(key) is not None:
            _fail("T1 panel cannot declare another setting or knockout")
    if "split" in value and value["split"] != "val":
        _fail("validation panel split must be val")
    for key in ("label", "floor_model", "genes_file", "genes_sha256"):
        if key in value and (type(value[key]) is not str or not 0 < len(value[key]) <= 512):
            _fail("panel text must be nonempty and bounded")
    if "genes_file" in value and not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value["genes_file"]):
        _fail("panel gene filename must be a basename")
    if "genes_sha256" in value and not re.fullmatch(r"[0-9a-f]{16,64}", value["genes_sha256"]):
        _fail("panel gene hash must be a 16..64 character hex identity")
    for key in ("obs_required", "obsm_required"):
        if key in value:
            names = value[key]
            if (
                not isinstance(names, list)
                or len(names) > 128
                or any(type(n) is not str or not 0 < len(n) <= 128 for n in names)
                or len(set(names)) != len(names)
            ):
                _fail("panel required fields must be a bounded unique text list")
    return clone(value)


def _body(panel_record: dict, scorer_identity: dict) -> dict:
    panel = _panel(panel_record)
    if not isinstance(scorer_identity, dict) or not scorer_identity:
        _fail("an explicit nonempty scorer identity is required")
    _bounded(scorer_identity, 16384)
    return {
        "schema_version": 1,
        "name": NAME,
        "panel_record": panel,
        # Caller-defined, bounded opaque JSON; every field participates in the hash.
        "scorer_identity": clone(scorer_identity),
        "metric_order": list(METRICS),
        "metrics": {
            m: {
                "direction": DIRECTIONS[m],
                "weight": WEIGHTS[m],
                "floor": panel["anchors"][m]["floor"],
                "ceiling": panel["anchors"][m]["ceiling"],
            }
            for m in METRICS
        },
        "sampling": {
            "subsample_seeds": list(range(1000, 1010)),
            "rng": "numpy.random.default_rng",
            "reference_target_rng": "shared_stream_reference_draw_then_target_draw_per_seed",
            "reference": {
                "stage": "E9.5",
                "fraction": 0.1,
                "replace": False,
                "count_rounding": "python_round",
                "materialize_rows_sorted": True,
            },
            "target": {
                "stage": "E10.5",
                "fraction": 0.1,
                "replace": False,
                "count_rounding": "python_round",
                "materialize_rows_sorted": True,
                "half_split": {
                    "implementation": "common.core_metrics.split_half",
                    "input_order": "sorted_selected_target_rows",
                    "seed": 0,
                    "truth": "first_half",
                    "ceiling": "second_half",
                    "first_half_count": "floor(sampled_target_count/2)",
                },
            },
            "metric_seed": 0,
            "prediction": {"sampling": "none", "rows": "all", "allow_gene_reorder": False},
            "matrix_transform": "float32_no_renormalization",
            "frozen_probe": {
                "fit_partition": "truth_first_half",
                "fit_frequency": "once_per_subsample_seed_and_target",
                "fit_before_scoring_cases": True,
                "reuse_scope": "all_predictions_floor_and_ceiling_for_the_same_truth_half",
                "implementation_and_defaults": "scorer_identity",
                "seed_or_cap_override": False,
            },
        },
        "transform": {
            "distance_floor": "abs(ceiling-floor)",
            "distance_value": "ceiling-value_if_higher_else_value-ceiling",
            "denominator": "distance_floor+distance_value",
            "epsilon": 1e-9,
            "denominator_le_epsilon_skill": 1.0,
            "upper_clip": 1.0,
            "lower_clip": None,
            "scale": 100.0,
            "missing_or_nonfinite_diagnostic_skill": 0.0,
        },
        "comparison": {
            "requires_all_four_finite": True,
            "unknown_metrics": "error",
            "renormalize_remaining_weights": False,
            "incomplete_headline": None,
            "official_score": False,
        },
    }


def build_protocol(panel_record: dict, *, scorer_identity: dict) -> dict:
    """Freeze T1:val rules and caller identities into an independent content ref."""
    body = _body(panel_record, scorer_identity)
    sha = digest(body)
    return {**body, "ref": {"id": "validation_protocol_" + sha[:32], "sha256": sha}}


def validate_protocol(value: dict) -> dict:
    """Strict root/rule validation and full content-ref verification; return a copy."""
    _bounded(value, 131072)
    _keys(value, _BODY_FIELDS | {"ref"})
    expected = build_protocol(value["panel_record"], scorer_identity=value["scorer_identity"])
    if canonical(value) != canonical(expected):
        _fail("protocol rules, identity or content ref differ from the frozen v1 definition")
    return expected


def score_panel(raw_metrics: dict, protocol: dict) -> dict:
    """Return finite JSON; only a complete/error-free result gets a headline.

    `diagnostic_headline` preserves the historical zero-skill treatment without
    promoting a missing/nonfinite/unknown metric result into comparison evidence.
    """
    frozen = validate_protocol(protocol)
    if (
        not isinstance(raw_metrics, dict)
        or len(raw_metrics) > 64
        or any(type(k) is not str or len(k) > 128 for k in raw_metrics)
    ):
        raise ProtocolError("VALIDATION_RAW", "raw metrics must be a bounded metric mapping")
    raw = {}
    skills = {}
    errors = [
        {"code": "UNKNOWN_METRIC", "metric": key} for key in sorted(set(raw_metrics) - set(METRICS))
    ]
    finite = 0
    for metric in METRICS:
        value = raw_metrics.get(metric)
        issue = None
        if metric not in raw_metrics:
            issue = "MISSING_METRIC"
        elif value is None:
            issue = "NULL_METRIC"
        elif type(value) not in {int, float}:
            issue = "NONNUMERIC_METRIC"
        else:
            try:
                value = float(value)
                if not math.isfinite(value):
                    issue = "NONFINITE_METRIC"
            except (OverflowError, ValueError):
                issue = "NONFINITE_METRIC"
        if issue is not None:
            errors.append({"code": issue, "metric": metric})
            raw[metric] = None
            skills[metric] = 0.0
            continue
        finite += 1
        raw[metric] = value
        rule = frozen["metrics"][metric]
        floor, ceiling = rule["floor"], rule["ceiling"]
        distance_floor = abs(ceiling - floor)
        distance = ceiling - value if ceiling > floor else value - ceiling
        denominator = distance_floor + distance
        skill = 1.0 if denominator <= 1e-9 else float(min(distance_floor / denominator, 1.0))
        skills[metric] = 100.0 * skill
    diagnostic = sum(WEIGHTS[m] * skills[m] for m in METRICS)
    complete = finite == len(METRICS) and not errors
    return {
        "protocol_ref": clone(frozen["ref"]),
        "raw": raw,
        "skills": skills,
        "headline": diagnostic if complete else None,
        "eligible_for_comparison": complete,
        "diagnostic_headline": diagnostic,
        "completeness": {
            "expected_metrics": len(METRICS),
            "finite_metrics": finite,
            "complete": complete,
            "comparison_eligible": complete,
        },
        "errors": errors,
    }
