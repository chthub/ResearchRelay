"""Synthetic T2/T3 rows, public delivery mapping and old truncated audit evidence."""

import statistics
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy import sparse

from researchrelay.harness.runfiles import read_jsonl

from .test_vec_closeout_plugins import load, put

BOARDS = ["T2:embryo:val_interp", "T2:heart:val_interp", "T2:heart:val_extrap"]
T2_NAMES = [
    "de_score",
    "de_direction",
    "mmd_u",
    "variogram",
    "d2_shape",
    "occupancy_dice",
    "scale_log_ratio",
    "neighborhood_mmd",
]


def score_candidate(n, task="T2", parent=0, delta=None, accepted=True):
    boards = BOARDS if task == "T2" else ["T3:gata4"]
    rows = []
    for board, change in zip(boards, delta or [0] * len(boards), strict=True):
        for seed in range(1000, 1010):
            if task == "T2":
                skills = {name: 0.0 for name in T2_NAMES}
                skills["de_score"] = 8 * change
                score = change
            else:
                skills = {
                    "de_score": 20 + change,
                    "de_direction": 40 - 2 * change,
                    "severity_slope": 30 + 4 * change,
                    "mmd_u": 50.0,
                    "variogram": 50.0,
                }
                score = sum(
                    skills[m] * w
                    for m, w in {
                        "de_score": 0.3,
                        "de_direction": 0.25,
                        "severity_slope": 0.25,
                        "mmd_u": 0.12,
                        "variogram": 0.08,
                    }.items()
                )
            raw = {
                name: (-value if name == "severity_slope" else value)
                for name, value in skills.items()
            }
            rows.append(
                {
                    "board": board,
                    "seed": seed,
                    "score": score,
                    "skills": skills,
                    "raw": raw,
                    "weight": 1,
                }
            )
    source = "/materials/baseline" if parent == 0 else f"/work/worker_reviewer{parent}/output"
    return {
        "number": n,
        "status": "accepted" if accepted else "not_accepted",
        "instruction": f"Exact implementation parent is {source}/predict.py. "
        "Change only heart extrapolation expression.",
        "evaluation": {
            "valid": True,
            "score": statistics.mean(r["score"] for r in rows),
            "metrics": {"rows": list(reversed(rows))},
        },
    }


def config(root, task="T2"):
    cases = (
        [
            {
                "board": b,
                "prediction": f"{i}.h5ad",
                **(
                    {
                        "delivery_board": "T2:embryo:test_interp"
                        if i == 0
                        else "T2:heart:test_extrap"
                    }
                    if i != 1
                    else {}
                ),
            }
            for i, b in enumerate(BOARDS)
        ]
        if task == "T2"
        else [
            {
                "board": "T3:gata4",
                "delivery_board": "T3:bcatenin",
                "prediction": "prediction.h5ad",
                "reference": "reference",
            }
        ]
    )
    value = {
        "cases": cases,
        "sampling": {"seeds": list(range(1000, 1010))},
        "panel_input": "panels",
    }
    put(root / "evaluations/execution_1/request/request.json", {"parameters": value})
    return value


@pytest.mark.parametrize(
    ("instruction", "expected"),
    [
        (
            "Exact implementation parent /work/worker_reviewer9/output/predict.py; "
            "geometry component /work/worker_reviewer4/output; "
            "helper /work/worker_reviewer5/output. "
            "Supporting exact parent4 actual H5ADs /work/worker_reviewer4/output/.",
            9,
        ),
        (
            "Donor exact parent4 /work/worker_reviewer4/output. "
            "Exact implementation parent /work/worker_reviewer9/output/predict.py.",
            9,
        ),
        ("Exact parent /work/worker_reviewer11/output; donor /work/worker_reviewer4/output.", 11),
        ("Exact deployment parent17. Donor /work/worker_reviewer18/output.", 17),
        (
            "Copy /work/worker_reviewer18/output and /work/worker_reviewer19/output. "
            "Relative to exact17 change embryo geometry.",
            17,
        ),
        ("Exact parent is /materials/baseline; donor /work/worker_reviewer4/output.", 0),
        ("Compare /work/worker_reviewer18/output and /work/worker_reviewer19/output.", "unknown"),
    ],
)
def test_exact_parent_declaration_precedes_donors(instruction, expected):
    plugin = load("examples/vec/t2_audit.py")
    assert plugin.exact_parent(instruction) == expected


def test_implementation_parent_is_precedes_donor():
    instruction = (
        "Implementation parent is /work/worker_reviewer8/output/predict.py. "
        "Donor is /work/worker_reviewer3/output/predict.py."
    )
    assert load("examples/vec/vec_audit.py").parent(instruction) == 8
    assert load("examples/vec/t2_audit.py").exact_parent(instruction) == 8


def test_changed_heart_interpolation_is_not_extrapolation():
    plugin = load("examples/vec/vec_audit.py")
    assert plugin.changed_boards("Changed board heart interpolation DEVELOPMENT ONLY;", BOARDS) == [
        "T2:heart:val_interp"
    ]
    assert plugin.changed_boards("Changed board: heart extrapolation.", BOARDS) == [
        "T2:heart:val_extrap"
    ]


@pytest.mark.parametrize("problem", ["null_score", "short_table"])
def test_t2_public_audit_does_not_claim_partial_pairs(tmp_path, problem):
    root, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    baseline, candidate = score_candidate(0), score_candidate(1)
    # The default declaration says only heart extrapolation changed.
    rows = candidate["evaluation"]["metrics"]["rows"]
    if problem == "null_score":
        # Remove all valid draws of a board also used for delivery.
        for row in rows:
            if row["board"] == BOARDS[0]:
                row["score"] = None
        candidate["evaluation"].update(valid=False, score=None)
        candidate["accepted"] = False
    else:
        rows.remove(next(row for row in rows if row["board"] == BOARDS[0]))
    config(root)
    put(root / "result.json", {"baseline": baseline, "history": [candidate]})
    report = load("examples/vec/vec_audit.py").audit(root, out)
    row = report["experiments"][1]
    assert row == report["paired_experiments"][1]
    board = row["boards"][BOARDS[0]]
    assert board["compared_rows"] == (0 if problem == "null_score" else 9)
    assert not board["parent_rows_exact"]
    assert not board["fixed_gain"]["complete_pairing"] and board["fixed_gain"]["mean"] is None
    assert report["unchanged_rows"] == {
        "equal": 10 + board["equal_rows"], "total": 20, "unavailable": 10 - board["compared_rows"],
    }
    assert row["delivery_related"]["mean"] is None


@pytest.mark.parametrize("duplicate_parent", [False, True])
def test_t2_audit_excludes_conflicting_duplicate_rows_from_headline(tmp_path, duplicate_parent):
    root, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    baseline, candidate = score_candidate(0), score_candidate(1)
    rows = (baseline if duplicate_parent else candidate)["evaluation"]["metrics"]["rows"]
    original = next(row for row in rows if row["board"] == BOARDS[0])
    rows.insert(0, {**original, "score": original["score"] + 99})
    config(root)
    put(root / "result.json", {"baseline": baseline, "history": [candidate]})
    report = load("examples/vec/vec_audit.py").audit(root, out)
    assert report["unchanged_rows"] == {"equal": 19, "total": 20, "unavailable": 1}
    affected = report["experiments"][0 if duplicate_parent else 1]
    assert any("Duplicate board/seed" in problem for problem in affected["row_problems"])
    assert not report["experiments"][1]["boards"][BOARDS[0]]["parent_rows_exact"]
    assert "19/20" in (out / "report.md").read_text()
    assert "1 unavailable" in (out / "report.md").read_text()


def test_t2_audit_uses_case_weights_in_both_report_views(tmp_path):
    root, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    baseline, candidate = score_candidate(0), score_candidate(1, delta=[4, 0, 0])
    for record in (baseline, candidate):
        for row in record["evaluation"]["metrics"]["rows"]:
            if row["board"] == BOARDS[0]:
                row["weight"] = 3
    config(root)
    put(root / "result.json", {"baseline": baseline, "history": [candidate]})
    report = load("examples/vec/vec_audit.py").audit(root, out)
    for field in ("experiments", "paired_experiments"):
        assert report[field][1]["overall"]["fixed_gain"]["mean"] == pytest.approx(12 / 5)
        assert report[field][1]["delivery_related"]["mean"] == 3


def test_t2_additive_fields_intervals_delivery_related_and_unchanged_rows(tmp_path):
    root, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    baseline = score_candidate(0)
    one = score_candidate(1, delta=[3, 0, 6])
    two = score_candidate(2, parent=1, delta=[3, 0, 9])
    # An explicit implementation parent with "is" takes priority over the donor.
    two["instruction"] += " Donor /work/worker_reviewer7/output/predict.py."
    put(
        root / "result.json",
        {
            "task": "vec_t2_research",
            "baseline": baseline,
            "history": [one, two],
            "selection": {"number": 1},
        },
    )
    config(root)
    for n, source in (
        (0, "def predict(): return 0\n"),
        (1, "def predict(): return 1\n"),
        (2, "def predict(): return 1\n"),
    ):
        directory = root / f"work/worker_reviewer{n}/output"
        directory.mkdir(parents=True)
        (directory / "predict.py").write_text(source)
        (directory / "model.npz").write_bytes(bytes([n]))
        if n == 0:
            baseline["candidate"] = str(directory)
    put(
        root / "result.json",
        {
            "task": "vec_t2_research",
            "baseline": baseline,
            "history": [one, two],
            "selection": {"number": 1},
        },
    )
    report = load("examples/vec/vec_audit.py").audit(root, out, {"half_size": 1})
    assert report["experiments"][2]["parent"] == 1
    assert report["experiments"][2]["overall"]["parent_gain"]["mean"] == 1
    entry = report["paired_experiments"][2]
    assert entry["parent"] == 1
    lineage = report["candidate_lineage"]["candidates"][-1]
    assert lineage["parent"] == 1
    assert lineage["resolved_parent"] == 1
    assert lineage["parent_chain"] == [2, 1, 0]
    markdown = (out / "report.md").read_text()
    assert "| Experiment | Parent | Resolved parent |" in markdown
    assert "| 2 | 1 | 1 |" in markdown
    assert entry["overall"]["parent_gain"]["mean"] == 1
    assert entry["delivery_related"]["parent_gain"]["mean"] == 1.5
    board = entry["boards"][BOARDS[2]]
    assert board["parent_gain"]["n"] == board["parent_gain"]["positive"] == 10
    assert board["parent_gain"]["ci95"] == [3, 3]
    assert board["weighted_parent"]["de_score"] == 3
    assert entry["boards"][BOARDS[1]]["equal_rows"] == 10
    assert entry["boards"][BOARDS[1]]["parent_rows_exact"]
    assert report["best_by_window"]["first"]["number"] == 1
    assert report["best_by_window"]["last"]["number"] == 2
    source = next(e for e in report["source_comparisons"] if e["number"] == 2)
    files = {e["file"]: e for e in source["files"]}
    assert files["predict.py"]["status"] == "identical"
    assert files["model.npz"]["status"] == "changed"
    assert (out / "metric-deltas.csv").is_file() and (out / "metric-summary.json").is_file()


def test_t3_pairing_components_nonseverity_selection_and_parent_text(tmp_path):
    root, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    base = score_candidate(0, "T3")
    one = score_candidate(1, "T3", delta=[1])
    two = score_candidate(2, "T3", parent=1, delta=[2])
    two["instruction"] = (
        "Test transport on exact parent1. Parent source/support: "
        "/work/worker_reviewer1/output/predict.py; donor /work/worker_reviewer8/output."
    )
    put(
        root / "result.json",
        {
            "task": "vec_t3_research",
            "baseline": base,
            "history": [one, two],
            "selection": {"number": 1},
        },
    )
    config(root, "T3")
    plugin = load("examples/vec/vec_audit.py")
    report = plugin.audit(root, out, {"half_size": 1})
    assert report["task"] == "T3" and report["selected_number"] == 1
    assert report["candidate_lineage"]["best_number"] == 2
    assert report["candidate_lineage"]["candidates"][-1]["parent_chain"] == [2, 1, 0]
    gain = report["experiments"][1]["overall"]["fixed_gain"]
    assert gain["mean"] == pytest.approx(0.8)
    assert gain["nonseverity"]["mean"] == pytest.approx(-0.2)
    assert gain["components"]["severity_slope"]["weighted_gain"] == 1
    assert gain["components"]["severity_slope"]["raw_delta"] == -4
    assert report["deliveries"][0]["exists"] is False
    assert "one prediction" in report["pairing_note"]


@pytest.mark.parametrize("problem", ["duplicate", "missing", "both_missing", "nonfinite"])
def test_t3_pairing_evidence_is_not_silently_completed(tmp_path, problem):
    root, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    base, one = score_candidate(0, "T3"), score_candidate(1, "T3", delta=[1])
    rows = one["evaluation"]["metrics"]["rows"]
    if problem == "duplicate":
        rows.append(rows[0])
    elif problem in {"missing", "both_missing"}:
        rows.pop()
        if problem == "both_missing":
            base["evaluation"]["metrics"]["rows"].pop()
    else:
        rows[0]["score"] = float("nan")
    put(root / "result.json", {"baseline": base, "history": [one]})
    config(root, "T3")
    report = load("examples/vec/vec_audit.py").audit(root, out)
    gain = report["experiments"][1]["overall"]["fixed_gain"]
    assert not gain["complete_pairing"] and gain["mean"] is None
    assert report["experiments"][1]["outcome_label"] is None


@pytest.mark.parametrize("task", ["vec_t3_fast_flow", "vec_t2_empty", "vec_t1_empty", "unknown"])
def test_task_name_dispatch_without_rows_and_unknown(tmp_path, task):
    root, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    put(root / "result.json", {"task": task, "history": []})
    report = load("examples/vec/vec_audit.py").audit(root, out)
    assert report["applicable"] == (task != "unknown")
    if task == "vec_t3_fast_flow":
        assert report["candidate_lineage"]["best_number"] is None


def test_mixed_scoring_schemas_are_not_guessed(tmp_path):
    root, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    item = score_candidate(1, "T3", delta=[1])
    item["evaluation"]["metrics"]["rows"].append(
        {
            "replicate_id": "r1",
            "training_seed": 101,
            "generation_seed": 101,
            "scorer_seed": 1000,
            "metric": 2,
        }
    )
    put(root / "result.json", {"history": [item]})
    report = load("examples/vec/vec_audit.py").audit(root, out)
    assert report["applicable"] is False and "Mixed" in report["reason"]


def write_h5(path, matrix, genes, ids, coords, encoding="dense"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h:
        for name, values in (("var", genes), ("obs", ids)):
            group = h.create_group(name)
            group.attrs["_index"] = "names"
            group.create_dataset("names", data=values, dtype=h5py.string_dtype())
        if encoding == "dense":
            h.create_dataset("X", data=matrix)
        else:
            obj = sparse.csr_matrix(matrix) if encoding == "csr" else sparse.csc_matrix(matrix)
            x = h.create_group("X")
            x.attrs["encoding-type"] = encoding + "_matrix"
            x.attrs["shape"] = obj.shape
            for field in ("data", "indices", "indptr"):
                x.create_dataset(field, data=getattr(obj, field))
        h.create_group("obsm").create_dataset("spatial_3D", data=coords)


@pytest.mark.parametrize("encoding", ["dense", "csr", "csc"])
def test_t3_public_wt_mapping_and_canonical_delivery(tmp_path, encoding):
    root = tmp_path / "run"
    params = config(root, "T3")
    panel = tmp_path / "panel"
    genes = [f"g{i}" for i in range(101)]
    put(
        panel / "index.json",
        {"T3:bcatenin": {"genes_file": "genes.txt", "min_cells": 1, "max_cells": 4}},
    )
    (panel / "genes.txt").write_text("\n".join(genes) + "\n")
    matrix = np.zeros((5, 101), dtype=np.float32)
    matrix[:, 0] = np.log1p(10000)
    coords = np.arange(15).reshape(5, 3).astype(np.float64)
    wt = tmp_path / "public-wt.h5ad"
    write_h5(wt, matrix, genes, [f"c{i}" for i in range(5)], coords)
    chosen = matrix[[0, 2, 4]].copy()
    chosen[0, 1] = 0.2
    write_h5(
        root / "delivery/prediction.h5ad",
        chosen,
        genes,
        ["c0", "c2", "c4"],
        coords[[0, 2, 4]].astype(np.float32),
        encoding,
    )
    put(
        root / "agents/worker/host/paths.json",
        {
            "paths": [
                {"source": str(panel), "target": "/inputs/data/panels"},
                {"source": str(wt), "target": "/inputs/data/reference"},
            ]
        },
    )
    report = load("examples/vec/spatial_audit.py").check(root, params, wt_mapping=True)[0]
    assert report["passed"] and report["positive_genes_per_cell"]["below_100"] == 3
    assert report["wt_mapping"]["source_rows_found"] and report["wt_mapping"]["linspace_rows_exact"]
    assert report["wt_mapping"]["coordinate_match_exact_float32"]
    assert report["wt_mapping"]["changed_rows"] == 1


def test_private_wt_override_is_not_opened_and_public_duplicate_is_not_forbidden(
    tmp_path, monkeypatch
):
    root = tmp_path / "run"
    params = config(root, "T3")
    panel = tmp_path / "panel"
    put(
        panel / "index.json",
        {"T3:bcatenin": {"genes_file": "g.txt", "min_cells": 1, "max_cells": 3}},
    )
    (panel / "g.txt").write_text("g\n")
    truth = tmp_path / "T3-val/truth.h5ad"
    truth.parent.mkdir()
    truth.write_text("NOT HDF5: MUST NOT OPEN")
    write_h5(root / "delivery/prediction.h5ad", np.ones((1, 1)), ["g"], ["cell"], np.ones((1, 3)))
    put(
        root / "task.json",
        {
            "inputs": {"reference": str(truth)},
            "evaluator": {
                "private_inputs": {"truth": str(truth)},
                "delivery_inputs": {"reference": str(truth)},
            },
        },
    )
    put(
        root / "agents/worker/host/paths.json",
        {
            "paths": [
                {"source": str(panel), "target": "/inputs/data/panels"},
                {"source": str(truth), "target": "/inputs/data/reference"},
            ]
        },
    )
    original = h5py.File

    def guard(path, *args, **kwargs):
        assert Path(path) != truth
        return original(path, *args, **kwargs)

    # Only the prediction file is HDF5; the guard records every File call.
    monkeypatch.setattr(h5py, "File", guard)
    result = load("examples/vec/spatial_audit.py").check(root, params, wt_mapping=True)[0]
    assert result["wt_mapping"]["reason"] == "Reference is private; contents not opened"
    assert str(truth) in load("examples/vec/vec_audit.py").private_paths(root)
    public = tmp_path / "public.h5ad"
    put(
        root / "task.json",
        {
            "inputs": {"reference": str(public)},
            "evaluator": {
                "private_inputs": {"truth": str(truth)},
                "delivery_inputs": {"reference": str(public)},
            },
        },
    )
    forbidden = load("examples/vec/vec_audit.py").private_paths(root)
    assert str(public) not in forbidden and str(truth) in forbidden


@pytest.mark.parametrize("suffix", ['{"cut":', "invalid\n"])
def test_truncated_final_record_warning_is_distinct_from_complete_malformed_line(tmp_path, suffix):
    path = tmp_path / "trajectory.jsonl"
    path.write_text('{"valid":1}\n' + suffix)
    warnings: list[dict] = []
    before = path.read_bytes()
    if suffix.endswith("\n"):
        with pytest.raises(ValueError, match="Malformed audit input"):
            list(read_jsonl(path, strict=True, warnings=warnings))
    else:
        assert list(read_jsonl(path, strict=True, warnings=warnings)) == [(1, {"valid": 1})]
        assert len(warnings) == 1 and warnings[0]["line"] == 2
    assert path.read_bytes() == before
