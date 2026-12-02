"""Minimal planner declarations and static multi-file candidate comparisons."""

import pytest

from .test_spatial_closeout_plugins import config, score_candidate
from .test_vec_closeout_plugins import candidate, load, put


@pytest.mark.parametrize(
    ("module", "function"),
    [("vec_audit", "parent"), ("t1_audit", "parent"), ("t2_audit", "exact_parent")],
)
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Exact implementation parent is experiment 6, score 70.178664. "
            "Fixed /materials/baseline.",
            6,
        ),
        (
            "Exact implementation parent is accepted experiment 2: "
            "copy /work/worker_reviewer2/output/.",
            2,
        ),
        ("Exact parent: 12; donor /work/worker_reviewer4/output/.", 12),
        ("Exact parent copy 12; donor /work/worker_reviewer4/output/.", 12),
        ("Primary parent: experiment 12; donor /work/worker_reviewer4/output/.", 12),
        (
            "Exact starting parent: copy /work/worker_reviewer12/output/. "
            "Donor /work/worker_reviewer17/output/.",
            12,
        ),
        (
            "Exact parent: copy all six Python modules plus METHOD.md and sources.json from "
            "/work/worker_reviewer15/output/. Import ONLY cardiac correction from "
            "/work/worker_reviewer16/output/directional_consensus.py.",
            15,
        ),
        (
            "Exact parent copy all six Python modules plus METHOD.md/sources.json from "
            "/work/worker_reviewer29/output/. Component /work/worker_reviewer24/output/.",
            29,
        ),
        (
            "Exact parent: copy /materials/baseline/predict.py; "
            "donor /work/worker_reviewer4/output/.",
            0,
        ),
        ("Exact recovery-field-OFF ablation has parent 12; compare /materials/baseline.", 12),
        (
            "Run the exact recovery-field-OFF ablation of the current best accepted candidate "
            "/work/worker_reviewer12/output/ (strength32, mean72.350984). "
            "Read /work/worker_reviewer5/output/METHOD.md; compare /materials/baseline.",
            12,
        ),
        (
            "Predictor-identical selected-method evidence study. "
            "Copy /work/worker_reviewer15/output/predict.py, METHOD.md and sources.json; "
            "leave predict.py BYTE-IDENTICAL. Comparators /materials/baseline/predict.py "
            "and /work/worker_reviewer4/output/predict.py.",
            15,
        ),
        ("Exact parent: copy needed files. Donor /work/worker_reviewer4/output/.", "unknown"),
        ("Exact parent 12 /work/worker_reviewer13/output/.", "unknown"),
        ("Exact parent 12. Exact parent 13.", "unknown"),
        ("Compare /work/worker_reviewer12/output/ and /work/worker_reviewer13/output/.", "unknown"),
        ("The score is identical to experiment 15, so no new method.", "unknown"),
        ("Exact parent unknown; copy /work/worker_reviewer15/output/.", "unknown"),
        (
            "Exact parent /materials/baseline. Unsupported families retain exact parent.",
            0,
        ),
        (
            "Independently from /materials/baseline/predict.py; "
            "failed states use the exact parent Gaussian mapping.",
            0,
        ),
        (
            "Independently from /materials/baseline/predict.py "
            "(exact parent=fixed baseline, not experiment 1).",
            0,
        ),
        (
            "Final refinement on exact /work/worker_reviewer20/output/. "
            "Component implementation source is /work/worker_reviewer30/output/predict.py.",
            20,
        ),
        (
            "Evidence-only study: copy predictor and runtime package EXACTLY from "
            "/work/worker_reviewer29/output/predict.py, METHOD.md and sources.json. "
            "Study models /materials/baseline and /work/worker_reviewer28/output/.",
            29,
        ),
    ],
)
def test_parent_declaration_variants(module, function, text, expected):
    assert getattr(load(f"examples/vec/{module}.py"), function)(text) == expected


BOARDS = ["T2:embryo:val_interp", "T2:heart:val_extrap", "T2:heart:val_interp"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Changed boards/phases: embryo interpolation and heart extrapolation, both development "
            "and delivery; heart interpolation unchanged.",
            BOARDS[:2],
        ),
        ("Changed boards/phases embryo interpolation and heart extrapolation.", BOARDS[:2]),
        (
            "Change heart extrapolation population both phases only; "
            "interpolations stay25-identical.",
            [BOARDS[1]],
        ),
        ("Change heart extrapolation expression both phases only, not interpolation.", [BOARDS[1]]),
        (
            "Change ONLY T2:heart:val_interp development placement; "
            "both delivery branches unchanged.",
            [BOARDS[2]],
        ),
        (
            "Changed board/phases relative28: heart extrapolation development and delivery only.",
            [BOARDS[1]],
        ),
        ("Changed board: heart interpolation and extrapolation.", BOARDS[1:]),
        ("Changed board: heart expression.", None),
        (
            "Allow evidence to change coarse/context pair mass. "
            "Change heart extrapolation population both phases only; interpolations unchanged.",
            [BOARDS[1]],
        ),
        (
            "Change only heart fine_subtype_partition in both phases; "
            "both interpolations unchanged.",
            [BOARDS[1]],
        ),
        (
            "The only modeling change is\nin heart extrapolation in both phases.",
            [BOARDS[1]],
        ),
        ("Predictor-identical selected-method evidence study; public heart fold only.", []),
        ("Final evidence/package assignment; do NOT change the predictive method.", []),
        ("Evidence-only study: copy EXACTLY; do not modify executable predictor.", []),
        (
            "A context substitution. Heart extrapolation both phases only; "
            "interpolations unchanged.",
            [BOARDS[1]],
        ),
        (
            "Only heart extrapolation fine-population conditioning changes "
            "in development and delivery.",
            [BOARDS[1]],
        ),
        ("Explore both embryo and heart.", None),
        ("No declared board or tissue.", None),
    ],
)
def test_changed_scope_variants(text, expected):
    assert load("examples/vec/vec_audit.py").changed_boards(text, BOARDS) == expected


def test_t2_public_entry_multi_board_and_negative_phase_scope(tmp_path):
    run, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    first = score_candidate(1, delta=[1, 0, 2])
    first["instruction"] = (
        "Exact parent /materials/baseline. Changed boards/phases: embryo interpolation and "
        "heart extrapolation; heart interpolation unchanged."
    )
    second = score_candidate(2, parent=1, delta=[1, 0, 3])
    second["instruction"] = (
        "Allow evidence to change coarse/context pair mass. "
        "Exact parent /work/worker_reviewer1/output/. "
        "Change heart extrapolation expression both phases only, not interpolation."
    )
    put(run / "result.json", {"baseline": score_candidate(0), "history": [first, second]})
    config(run)
    report = load("examples/vec/vec_audit.py").audit(run, out)
    assert report["experiments"][1]["changed_boards"] == BOARDS[:2]
    assert report["experiments"][2]["changed_boards"] == [BOARDS[1]]
    assert report["candidate_lineage"]["candidates"][1]["changed_boards"] == BOARDS[:2]
    assert report["unchanged_rows"] == {"equal": 30, "total": 30, "unavailable": 0}


def test_t2_method_scope_fallback_agrees_with_lineage(tmp_path):
    run, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    first = score_candidate(1, delta=[0, 0, 2])
    first["instruction"] = (
        "Exact parent /materials/baseline. Change heart fine_subtype_partition in both phases."
    )
    method = run / "work/worker_reviewer1/output/METHOD.md"
    method.parent.mkdir(parents=True)
    method.write_text("The only modeling change is\nin heart extrapolation in both phases.\n")
    put(run / "result.json", {"baseline": score_candidate(0), "history": [first]})
    config(run)
    report = load("examples/vec/vec_audit.py").audit(run, out)
    assert report["experiments"][1]["changed_boards"] == [BOARDS[1]]
    assert report["experiments"][1]["scope_source"] == str(method.relative_to(run))
    assert report["candidate_lineage"]["candidates"][1]["changed_boards"] == [BOARDS[1]]
    assert report["unchanged_rows"] == {"equal": 20, "total": 20, "unavailable": 0}


@pytest.mark.parametrize("module", ["t1_audit", "t2_audit"])
def test_all_python_files_static_changes_and_nested_add_remove(tmp_path, module):
    run = tmp_path / "run"
    baseline = tmp_path / "baseline"
    current = run / "work/worker_reviewer1/output"
    for directory in (baseline, current):
        (directory / "pkg").mkdir(parents=True)
        (directory / "predict.py").write_text("def predict(): return 1\n")
    (baseline / "directional_consensus.py").write_text("def adjust(): return 1\n")
    (current / "directional_consensus.py").write_text("def adjust(): return 2\n")
    (baseline / "pkg/deleted.py").write_text("OLD = 1\n")
    (current / "pkg/added.py").write_text("NEW = 2\nraise RuntimeError('must not execute')\n")
    (baseline / "pkg/__init__.py").write_text("import math\n")
    (current / "pkg/__init__.py").write_text("import statistics\n")
    base, first = candidate(0, [0] * 10), candidate(1, [1] * 10)
    base["candidate"] = str(baseline)
    first["candidate"] = str(current)
    first["instruction"] = "Exact parent: copy /materials/baseline."
    if module == "t1_audit":
        out = tmp_path / "out"
        out.mkdir()
        put(run / "result.json", {"baseline": base, "history": [first]})
        report = load("examples/vec/vec_audit.py").audit(run, out)
        changes = report["candidate_lineage"]["candidates"][1]["source_changes"]
        assert changes["changed"] == ["directional_consensus.py:adjust"]
        assert changes["added"] == ["pkg/added.py:NEW"]
        assert changes["removed"] == ["pkg/deleted.py:OLD"]
        assert "directional_consensus.py (changed)" in (out / "report.md").read_text()
        files = changes["files"]
    else:
        changes = load("examples/vec/t2_audit.py").sources(
            run, {0: base, 1: first}, {0: 0, 1: 0}
        )[0]
        files = changes["files"]
        helper = next(f for f in files if f["file"] == "directional_consensus.py")
        assert helper["changed_functions"] == ["adjust"]
    assert {f["file"]: f["status"] for f in files} == {
        "predict.py": "identical",
        "directional_consensus.py": "changed",
        "pkg/__init__.py": "changed",
        "pkg/added.py": "added",
        "pkg/deleted.py": "removed",
    }
