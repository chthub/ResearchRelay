"""Primary-parent declarations and descriptive SD labels use stored evidence only."""

import pytest

from .test_vec_closeout_plugins import candidate, load, put


@pytest.mark.parametrize(
    ("module", "function"),
    [("vec_audit", "parent"), ("t1_audit", "parent"), ("t2_audit", "exact_parent")],
)
@pytest.mark.parametrize(
    ("instruction", "expected"),
    [
        (
            "Exact primary source /materials/baseline/predict.py; "
            "component source /work/worker_reviewer8/output/predict.py.",
            0,
        ),
        (
            "Exact primary parent /work/worker_reviewer10/output/predict.py. "
            "Exact component source /work/worker_reviewer4/output/predict.py.",
            10,
        ),
        (
            "Primary parent /work/worker_reviewer10/output/predict.py; "
            "auxiliary exact source /work/worker_reviewer14/output/predict.py.",
            10,
        ),
        (
            "Donor exact parent 4 /work/worker_reviewer4/output. "
            "Auxiliary exact source /work/worker_reviewer14/output. "
            "Primary parent: copy /work/worker_reviewer10/output/predict.py.",
            10,
        ),
        (
            "Auxiliary exact implementation parent /work/worker_reviewer14/output. "
            "Primary parent /work/worker_reviewer10/output; "
            "donor /work/worker_reviewer4/output.",
            10,
        ),
        (
            "Donor /work/worker_reviewer4/output. EXACT PRIMARY PARENT 10; "
            "auxiliary /work/worker_reviewer14/output.",
            10,
        ),
        (
            "Compare /work/worker_reviewer10/output and /work/worker_reviewer14/output.",
            "unknown",
        ),
    ],
)
def test_primary_precedes_component_auxiliary_and_donor(module, function, instruction, expected):
    plugin = load(f"examples/vec/{module}.py")
    assert getattr(plugin, function)(instruction) == expected


def test_t1_public_entry_primary_chains_and_negative_interval_within_one_sd(tmp_path):
    run, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    history = [candidate(n, [9] * 10) for n in (8, 9, 10, 14, 15, 16, 17)]
    by_number = {c["number"]: c for c in history}
    by_number[9]["instruction"] = (
        "Exact primary source /materials/baseline/predict.py; "
        "component source /work/worker_reviewer8/output/predict.py."
    )
    by_number[15]["instruction"] = (
        "Exact primary parent /work/worker_reviewer10/output/predict.py. "
        "Exact component source /work/worker_reviewer4/output/predict.py."
    )
    by_number[16].update(candidate(16, [10] * 10))
    by_number[16]["instruction"] = (
        "Primary parent /work/worker_reviewer10/output/predict.py; "
        "auxiliary exact source /work/worker_reviewer14/output/predict.py."
    )
    by_number[17].update(candidate(17, [9, 10] * 5, parent=16))
    put(run / "result.json", {"baseline": candidate(0, [0] * 10), "history": history})
    report = load("examples/vec/vec_audit.py").audit(run, out)
    lineage = report["candidate_lineage"]
    entries = {e["number"]: e for e in lineage["candidates"]}
    assert entries[9]["parent_chain"] == [9, 0]
    assert entries[15]["parent_chain"] == [15, 10, 0]
    assert entries[16]["parent_chain"] == [16, 10, 0]
    assert report["experiment_outcomes"]["counts"]["unavailable"] == 0
    assert lineage["best_number"] == 16
    # A mean within one SD can still have a wholly negative paired mean interval.
    assert entries[17]["indistinguishable"] is True
    interval = entries[17]["paired_to_best"]["ci95"]
    assert interval[0] < interval[1] < 0
    markdown = (out / "report.md").read_text()
    assert "Mean +/- sample SD includes 0 (descriptive only):" in markdown
    assert "candidate minus best paired 95% t interval:" in markdown
    assert str(interval) in markdown
    assert "Indistinguishable from best" not in markdown
    assert "not a significance test" in lineage["criterion"].lower()
    assert "equivalence" in lineage["criterion"]
