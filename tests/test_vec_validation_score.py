"""Pure numeric golden data; no real run, host path, target matrix or scorer import."""

import copy
import math

import pytest
from vec_tools.validation_score import (
    DIRECTIONS,
    METRICS,
    NAME,
    WEIGHTS,
    build_protocol,
    score_panel,
    validate_protocol,
)

from researchrelay.harness.contracts import ProtocolError, canonical, digest

# Minimal numeric rows transcribed from an existing local-validation report.
# Only content hashes and row positions identify provenance; no run/subject data.
GOLDEN_SOURCE_SHA256 = "e5f7da9b2abad0c6ee1bebdf576e2af0fe69dc48c3df7932770105567f22983a"
FORMULA_SOURCE_SHA256 = "8eee116987d59ded94f96fcb84af337417afd2a96966b6d3023d3089f4fd762e"
ANCHORS = {
    "de_score": {"floor": 0, "ceiling": 0.8464},
    "de_direction": {"floor": 0, "ceiling": 0.7901},
    "mmd_u": {"floor": 0.08359, "ceiling": 0.00406},
    "variogram": {"floor": 0.005219, "ceiling": 0.000158},
}
GOLDEN = [
    (
        0,
        [0, 0, 0.08261, 0.005227],
        [50, 50, 50.30996963562754, 49.96051332675221],
        50.08509355603871,
    ),
    (
        1,
        [0.7876, 0.7816, 0.00384, 0.000162],
        [93.50419796730004, 98.93563736538943, 100, 99.92102665350446],
        98.09416416387326,
    ),
    (
        6,
        [-0.139, 0.1884, 0.06707, 0.004994],
        [46.20591767660225, 56.76821382382526, 55.7948645994107, 51.13670809336163],
        52.70933387360241,
    ),
    (
        14,
        [-0.1506, 0.2097, 0.06812, 0.005272],
        [45.915156775523485, 57.65049252097775, 55.38686538059754, 49.73955773955773],
        52.455383486216114,
    ),
    (
        22,
        [-0.0314, 0.1969, 0.06445, 0.004948],
        [49.0894327804199, 57.11703896479433, 56.83962264150944, 51.37549487361689],
        53.87860370347977,
    ),
]


def panel():
    return {"key": "T1:val", "task": "T1", "anchors": copy.deepcopy(ANCHORS)}


def identity():
    return {"name": "pinned_test_scorer", "program_hashes": {"primary.py": "a" * 64}}


def protocol():
    return build_protocol(panel(), scorer_identity=identity())


def at(which):
    return {m: ANCHORS[m][which] for m in METRICS}


@pytest.mark.parametrize("which,expected", [("floor", 50.0), ("ceiling", 100.0)])
def test_anchor_endpoints(which, expected):
    result = score_panel(at(which), protocol())
    assert result["headline"] == expected
    assert set(result["skills"].values()) == {expected}
    assert result["completeness"]["comparison_eligible"] and not result["errors"]


@pytest.mark.parametrize("metric", METRICS)
def test_both_directions_and_exact_fixed_weights(metric):
    base = at("floor")
    span = abs(ANCHORS[metric]["ceiling"] - ANCHORS[metric]["floor"])
    sign = 1 if DIRECTIONS[metric] == "higher" else -1
    base[metric] += sign * span / 2
    result = score_panel(base, protocol())
    assert result["skills"][metric] == pytest.approx(100 / 1.5)
    assert result["headline"] == pytest.approx(50 + WEIGHTS[metric] * (100 / 1.5 - 50))
    base[metric] = ANCHORS[metric]["floor"] - sign * span
    assert score_panel(base, protocol())["skills"][metric] == pytest.approx(100 / 3)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("steps", [0.5, 1.0, 2.0])
def test_beyond_ceiling_clip_and_nonpositive_denominator(metric, steps):
    raw = at("ceiling")
    span = abs(ANCHORS[metric]["ceiling"] - ANCHORS[metric]["floor"])
    raw[metric] += (1 if DIRECTIONS[metric] == "higher" else -1) * span * steps
    result = score_panel(raw, protocol())
    assert result["skills"][metric] == 100 and result["headline"] == 100


@pytest.mark.parametrize("row,raw,skills,headline", GOLDEN)
def test_numeric_golden_exact_match(row, raw, skills, headline):
    assert row >= 0 and len(GOLDEN_SOURCE_SHA256) == len(FORMULA_SOURCE_SHA256) == 64
    result = score_panel(dict(zip(METRICS, raw, strict=True)), protocol())
    assert result["headline"] == headline
    assert result["skills"] == dict(zip(METRICS, skills, strict=True))
    assert result["diagnostic_headline"] == headline and not result["errors"]


@pytest.mark.parametrize("metric", METRICS)
def test_missing_does_not_renormalize_or_become_a_winning_headline(metric):
    raw = at("floor")
    del raw[metric]
    result = score_panel(raw, protocol())
    assert result["headline"] is None
    assert result["diagnostic_headline"] == 50 - 50 * WEIGHTS[metric]
    assert result["skills"][metric] == 0 and result["raw"][metric] is None
    assert result["completeness"]["finite_metrics"] == 3
    assert not result["completeness"]["comparison_eligible"]
    assert {"code": "MISSING_METRIC", "metric": metric} in result["errors"]


@pytest.mark.parametrize(
    "value,code",
    [
        (None, "NULL_METRIC"),
        (math.nan, "NONFINITE_METRIC"),
        (math.inf, "NONFINITE_METRIC"),
        (-math.inf, "NONFINITE_METRIC"),
        ("0.5", "NONNUMERIC_METRIC"),
        (True, "NONNUMERIC_METRIC"),
        ({}, "NONNUMERIC_METRIC"),
        (10**1000, "NONFINITE_METRIC"),
    ],
)
def test_invalid_raw_retains_issue_and_only_json_safe_diagnostics(value, code):
    raw = at("ceiling")
    raw["mmd_u"] = value
    result = score_panel(raw, protocol())
    assert result["headline"] is None and result["diagnostic_headline"] == 70
    assert result["raw"]["mmd_u"] is None and result["skills"]["mmd_u"] == 0
    assert not result["completeness"]["complete"]
    assert {"code": code, "metric": "mmd_u"} in result["errors"]
    canonical(result)  # NaN/inf are classified, never serialized into evidence.


def test_unknown_raw_field_is_not_silently_ignored():
    result = score_panel({**at("ceiling"), "unregistered": 0.5}, protocol())
    assert result["headline"] is None and result["diagnostic_headline"] == 100
    assert result["completeness"]["finite_metrics"] == 4
    assert not result["completeness"]["comparison_eligible"]
    assert result["errors"] == [{"code": "UNKNOWN_METRIC", "metric": "unregistered"}]


@pytest.mark.parametrize("raw", [[], None, {1: 0}, {str(i): 0 for i in range(65)}])
def test_invalid_raw_root_rejected(raw):
    with pytest.raises(ProtocolError, match="VALIDATION_RAW"):
        score_panel(raw, protocol())


def test_top_level_eligibility_matches_strict_completeness():
    for raw in (
        at("floor"),
        {},
        {**at("ceiling"), "mmd_u": math.nan},
        {**at("ceiling"), "extra": 0},
    ):
        result = score_panel(raw, protocol())
        assert result["eligible_for_comparison"] == result["completeness"]["comparison_eligible"]
        assert result["eligible_for_comparison"] == (result["headline"] is not None)


def test_empty_raw_has_four_errors_no_comparison():
    result = score_panel({}, protocol())
    assert len(result["errors"]) == 4 and result["diagnostic_headline"] == 0
    assert result["headline"] is None and result["completeness"]["finite_metrics"] == 0


@pytest.mark.parametrize("fault", ["missing", "extra", "equal", "reversed", "nan", "inf", "bool"])
def test_strict_anchor_validation(fault):
    record = panel()
    anchor = record["anchors"]["mmd_u"]
    if fault == "missing":
        del anchor["floor"]
    elif fault == "extra":
        anchor["unknown"] = 1
    elif fault == "equal":
        anchor["ceiling"] = anchor["floor"]
    elif fault == "reversed":
        anchor["floor"], anchor["ceiling"] = anchor["ceiling"], anchor["floor"]
    elif fault == "nan":
        anchor["floor"] = math.nan
    elif fault == "inf":
        anchor["floor"] = math.inf
    else:
        anchor["floor"] = True
    with pytest.raises(ProtocolError, match="VALIDATION_PROTOCOL"):
        build_protocol(record, scorer_identity=identity())


@pytest.mark.parametrize("fault", ["missing", "extra", "wrong", "nan", "bool"])
def test_weights_are_exact_v1_not_free_or_renormalized(fault):
    record = panel()
    record["weights"] = dict(WEIGHTS)
    if fault == "missing":
        del record["weights"]["mmd_u"]
    elif fault == "extra":
        record["weights"]["unregistered"] = 0
    elif fault == "wrong":
        record["weights"]["mmd_u"] = 0.31
    elif fault == "nan":
        record["weights"]["mmd_u"] = math.nan
    else:
        record["weights"]["mmd_u"] = True
    with pytest.raises(ProtocolError, match="VALIDATION_PROTOCOL"):
        build_protocol(record, scorer_identity=identity())


def test_protocol_explicit_sampling_clip_and_complete_ref():
    value = protocol()
    assert value["name"] == NAME
    assert value["ref"]["sha256"] == digest({k: v for k, v in value.items() if k != "ref"})
    assert value["ref"]["id"] == "validation_protocol_" + value["ref"]["sha256"][:32]
    sampling = value["sampling"]
    assert sampling["subsample_seeds"] == list(range(1000, 1010))
    assert sampling["reference"]["fraction"] == sampling["target"]["fraction"] == 0.1
    assert sampling["reference"]["count_rounding"] == "python_round"
    assert not sampling["reference"]["replace"] and not sampling["target"]["replace"]
    assert (
        sampling["reference_target_rng"] == "shared_stream_reference_draw_then_target_draw_per_seed"
    )
    assert sampling["reference"]["materialize_rows_sorted"]
    assert sampling["target"]["materialize_rows_sorted"]
    assert sampling["target"]["half_split"]["input_order"] == "sorted_selected_target_rows"
    assert sampling["target"]["half_split"]["seed"] == sampling["metric_seed"] == 0
    probe = sampling["frozen_probe"]
    assert probe["fit_before_scoring_cases"]
    assert probe["fit_frequency"] == "once_per_subsample_seed_and_target"
    assert probe["reuse_scope"] == "all_predictions_floor_and_ceiling_for_the_same_truth_half"
    assert probe["implementation_and_defaults"] == "scorer_identity"
    assert probe["seed_or_cap_override"] is False
    assert sampling["prediction"]["sampling"] == "none"
    assert sampling["prediction"]["rows"] == "all"
    assert value["transform"]["epsilon"] == 1e-9 and value["transform"]["lower_clip"] is None
    assert value["comparison"]["renormalize_remaining_weights"] is False
    assert validate_protocol(value) == value and validate_protocol(value) is not value


@pytest.mark.parametrize("change", ["anchor", "identity", "metadata"])
def test_all_identity_or_parameter_changes_change_content_ref(change):
    record, scorer = panel(), identity()
    before = build_protocol(record, scorer_identity=scorer)
    if change == "anchor":
        record["anchors"]["de_score"]["ceiling"] = 0.9
    elif change == "identity":
        scorer["program_hashes"]["primary.py"] = "b" * 64
    else:
        record["label"] = "new explicit panel metadata"
    after = build_protocol(record, scorer_identity=scorer)
    assert after["ref"] != before["ref"]
    assert validate_protocol(after) == after


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", True),
        ("name", "other"),
        ("unknown", 1),
        ("sampling", {}),
        ("transform", {}),
        ("comparison", {}),
        ("metric_order", list(reversed(METRICS))),
    ],
)
def test_root_unknown_or_tampered_rules_fail(field, value):
    changed = protocol()
    changed[field] = value
    with pytest.raises(ProtocolError, match="VALIDATION_PROTOCOL"):
        validate_protocol(changed)


def test_rehash_does_not_legitimize_changed_weights_or_sampling():
    for field in ("weights", "sampling"):
        changed = protocol()
        if field == "weights":
            changed["metrics"]["mmd_u"]["weight"] = 0.31
        else:
            changed["sampling"]["subsample_seeds"] = [0]
        sha = digest({k: v for k, v in changed.items() if k != "ref"})
        changed["ref"] = {"id": "validation_protocol_" + sha[:32], "sha256": sha}
        with pytest.raises(ProtocolError, match="VALIDATION_PROTOCOL"):
            validate_protocol(changed)


def test_hash_mismatch_missing_ref_and_extra_ref_fields_rejected():
    for variant in ("missing", "hash", "extra"):
        changed = protocol()
        if variant == "missing":
            del changed["ref"]
        elif variant == "hash":
            changed["ref"]["sha256"] = "0" * 64
        else:
            changed["ref"]["extra"] = 1
        with pytest.raises(ProtocolError, match="VALIDATION_PROTOCOL"):
            validate_protocol(changed)


@pytest.mark.parametrize(
    "record",
    [
        {"key": "T1:test", "task": "T1", "anchors": ANCHORS},
        {"key": "T1:val", "task": "T2", "anchors": ANCHORS},
        {**panel(), "unknown": 1},
        {**panel(), "needs_coords": True},
        {**panel(), "min_cells": True},
        {**panel(), "min_cells": 20, "max_cells": 10},
        {**panel(), "genes_file": "../unsafe"},
    ],
)
def test_wrong_or_unsupported_panel_metadata_rejected(record):
    with pytest.raises(ProtocolError, match="VALIDATION_PROTOCOL"):
        build_protocol(record, scorer_identity=identity())


@pytest.mark.parametrize("scorer", [{}, None, {"invalid": math.inf}, {"big": "x" * 16385}])
def test_scorer_identity_is_required_finite_and_bounded(scorer):
    with pytest.raises(ProtocolError, match="VALIDATION_PROTOCOL"):
        build_protocol(panel(), scorer_identity=scorer)


def test_full_panel_and_caller_identity_preserved_without_aliases():
    record = {
        **panel(),
        "label": "validation",
        "setting": None,
        "split": "val",
        "target_ko": None,
        "n_genes": 32,
        "min_cells": 2,
        "max_cells": 20,
        "needs_coords": False,
        "genes_file": "panel.txt",
        "genes_sha256": "a" * 64,
        "obs_required": [],
        "obsm_required": [],
        "public": True,
        "weights": dict(WEIGHTS),
    }
    scorer = {**identity(), "caller_metadata": {"revision": "explicit", "flags": [True, None]}}
    result = build_protocol(record, scorer_identity=scorer)
    assert result["panel_record"] == record and result["scorer_identity"] == scorer
    record["anchors"]["mmd_u"]["floor"] = 9
    scorer["caller_metadata"]["revision"] = "mutated"
    assert validate_protocol(result) == result


def test_nested_shared_and_cyclic_identity_are_bounded():
    shared = ["x" * 100] * 256
    nested = {"fanout": [shared] * 256}
    with pytest.raises(ProtocolError, match="VALIDATION_PROTOCOL"):
        build_protocol(panel(), scorer_identity=nested)
    cyclic = {}
    cyclic["self"] = cyclic
    with pytest.raises(ProtocolError, match="VALIDATION_PROTOCOL"):
        build_protocol(panel(), scorer_identity=cyclic)


def test_no_files_subprocess_official_scorer_or_output_scripts_used(monkeypatch):
    import builtins
    import subprocess

    def denied(*args, **kwargs):
        raise AssertionError("pure protocol/score attempted external execution or IO")

    original_import = builtins.__import__

    def import_guard(name, *args, **kwargs):
        if name.startswith(("score_h5ad", "veckit", "T1", "outputs")):
            denied()
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_guard)
    monkeypatch.setattr(builtins, "open", denied)
    monkeypatch.setattr(subprocess, "run", denied)
    monkeypatch.setattr(subprocess, "Popen", denied)
    assert (
        score_panel(at("floor"), build_protocol(panel(), scorer_identity=identity()))["headline"]
        == 50
    )
