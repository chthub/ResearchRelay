"""Offline plugin CLI, timestamped spans and legacy evidence compatibility."""

import json
import os
import statistics
from datetime import datetime
from pathlib import Path

import pytest
from test_harness_engine import run

from researchrelay.harness import cli, events
from researchrelay.harness.plugins.generic import audit


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_event_write_failure_does_not_interrupt_run(tmp_path, monkeypatch, caplog):
    original = Path.open

    def fail_event(self, *args, **kwargs):
        if self.name == "events.jsonl":
            raise OSError("test event disk failure")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_event)
    result, _, _, _ = run(tmp_path)
    assert result["status"] == "completed"
    assert "execution continues" in caplog.text


def test_audit_cli_file_and_module_plugins_new_output_and_readonly_run(tmp_path):
    _, _, _, root = run(tmp_path)
    plugin = tmp_path / "extra.py"
    plugin.write_text(
        "def audit(run_dir, out_dir):\n"
        "    (out_dir / 'report.md').write_text('extra report')\n"
        "    return {'observed': (run_dir / 'result.json').is_file()}\n"
    )
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    args = cli.parser().parse_args(
        [
            "audit",
            "--run",
            str(root),
            "--plugin",
            str(plugin),
            "--plugin",
            "researchrelay.harness.plugins.generic",
        ]
    )
    first, second = cli.dispatch(args), cli.dispatch(args)
    assert first["output"] != second["output"]
    assert Path(first["output"]).parent == root.parent / "audit"
    assert len(first["plugins"]) == 3
    assert json.loads((Path(first["plugins"][1]["output"]) / "report.json").read_text()) == {
        "observed": True
    }
    report = json.loads((Path(first["plugins"][0]["output"]) / "report.json").read_text())
    assert report["timing_source"] == "event_timestamp"
    assert report["stages"]["assumption"]["peak_concurrency"] == 1
    assert report["stages"]["review"]["intervals"] == 1
    assert before == {
        p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()
    }


@pytest.mark.parametrize("layout", ["legacy", "jsonl"])
def test_legacy_mtime_evaluation_and_accounting(tmp_path, layout):
    root, out = tmp_path / "run", tmp_path / "audit"
    out.mkdir()
    evaluation = {"valid": True, "score": 2, "metrics": {}}
    put(
        root / "state.json",
        {"history": [{"number": 1, "accepted": True, "attempt": 2, "evaluation": evaluation}]},
    )
    (root / "events.jsonl").write_text('{"phase":"reviewed"}\n')
    request = root / "evaluations/execution_1/request/request.json"
    put(request, {"phase": "development"})
    score = root / "evaluations/execution_1/work/result.json"
    put(score, evaluation)
    os.utime(request, (100, 100))
    os.utime(score, (107, 107))
    agent = root / "agents" / ("worker_1" if layout == "legacy" else "worker_reviewer1-worker")
    put(agent / "host/role.json", {"role": "worker"})
    if layout == "legacy":
        put(agent / "host/request.json", {"number": 1})
    else:
        (agent / "host/request.jsonl").write_text('{"number":1}\n{"repair":{"feedback":"fix"}}\n')
    log = agent / "logs/trajectory.jsonl"
    log.parent.mkdir()
    log.write_text(
        "\n".join(
            json.dumps(e)
            for e in [
                {
                    "entry": {
                        "customType": "research_model_call",
                        "timestamp": "2026-01-01T00:00:00Z",
                        "data": {"phase": "start", "call_id": "a"},
                    }
                },
                {
                    "entry": {
                        "customType": "research_model_call",
                        "timestamp": "2026-01-01T00:00:02Z",
                        "data": {"phase": "end", "call_id": "a", "outcome": "error"},
                    }
                },
                {"type": "auto_retry_start"},
                {"type": "auto_retry_end"},
                {
                    "type": "tool_execution_end",
                    "toolCallId": "tool1",
                    "toolName": "read",
                    "isError": True,
                },
            ]
        )
        + "\n"
    )
    session = [
        {"type": "session", "id": "s", "timestamp": "t", "cwd": "w"},
        {"type": "compaction", "id": "c"},
    ]
    for name in ("a", "b"):
        path = agent / f"pi-home/sessions/{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(e) for e in session) + "\n")
    report = audit(root, out)
    assert report["timing_source"] == "legacy_file_mtime"
    assert report["experiments"][0]["evaluation_seconds"]["scoring"] == 7
    assert report["experiments"][0]["repair_rounds"] == 2
    assert report["totals"]["requests"] == report["totals"]["failed"] == 1
    assert report["totals"]["compactions"] == 1
    assert report["totals"]["auto_retry_start"] == report["totals"]["auto_retry_end"] == 1
    assert report["instances"][0]["experiment"] == 1
    assert report["instances"][0]["tools"] == {"read": 1}
    assert report["instances"][0]["isError"] == 1


@pytest.mark.parametrize("worker_name", ["worker.jsonl", "timestamp_worker.jsonl", "opaque.jsonl"])
def test_shared_native_sessions_attribute_compactions_to_owner(tmp_path, worker_name):
    root, out = tmp_path / "run", tmp_path / "audit"
    out.mkdir()
    sessions = root / "sessions/worker_reviewer12"
    sessions.mkdir(parents=True)
    for name, role in [
        (worker_name, "worker"),
        ("timestamp_reviewer.jsonl", "experiment_reviewer"),
        ("timestamp_finish_reviewer.jsonl", "finish_reviewer"),
        ("planner.jsonl", "planner"),
    ]:
        (sessions / name).write_text(
            json.dumps({"type": "session", "id": role})
            + "\n"
            + json.dumps(
                {
                    "type": "compaction",
                    "id": role + "-c",
                    **({"role": role} if name == "opaque.jsonl" else {}),
                }
            )
            + "\n"
        )
    for suffix, role in [
        ("reviewer", "experiment_reviewer"),  # Iterated before worker, sharing the same files.
        ("worker", "worker"),
        ("finish", "finish_reviewer"),
        ("planner", "planner"),
    ]:
        agent = root / f"agents/worker_reviewer12-{suffix}"
        put(agent / "host/role.json", {"role": role})
        (agent / "pi-home").mkdir()
        (agent / "pi-home/sessions").symlink_to(sessions)
    report = audit(root, out)
    assert report["totals"]["compactions"] == 4
    for role in ("worker", "experiment_reviewer", "finish_reviewer", "planner"):
        assert report["roles"][role]["compactions"] == 1
        event = next(e for e in report["lifecycle"]["compactions"] if e["role"] == role)
        instance = next(p for p in report["instances"] if p["instance"] == event["instance"])
        assert instance["role"] == role


def test_event_duration_and_reuse_are_authoritative(tmp_path):
    root, out = tmp_path / "run", tmp_path / "audit"
    root.mkdir()
    out.mkdir()
    put(
        root / "result.json",
        {"history": [{"number": 1, "accepted": True, "evaluation": {"score": 3}}]},
    )
    controlled = []
    for kind, stamp in [
        ("scoring_start", "2026-01-01T00:00:00+00:00"),
        ("scoring_end", "2026-01-01T00:00:03+00:00"),
    ]:
        events.emit(root, kind, experiment=1, reused=True)
        # Controlled timestamps test event-time preference over filesystem clocks.
        value = json.loads((root / "events.jsonl").read_text().splitlines()[-1])
        offset = datetime.fromisoformat(value["timestamp"]).utcoffset()
        assert offset is not None and offset.total_seconds() == 0
        value["timestamp"] = stamp
        controlled.append(value)
    (root / "events.jsonl").write_text("".join(json.dumps(v) + "\n" for v in controlled))
    report = audit(root, out)
    assert report["timing_source"] == "event_timestamp"
    assert report["experiments"][0]["evaluation_seconds"]["scoring"] == 3
    assert report["evaluations"][0]["reused"] is True


@pytest.fixture
def vec_plugin():
    import importlib.util

    path = Path(__file__).parents[1] / "examples/vec/vec_audit.py"
    spec = importlib.util.spec_from_file_location("vec_audit_test", path)
    assert spec and spec.loader
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    return plugin


def test_vec_parent_scope_unknown_and_t1_not_applicable(tmp_path, vec_plugin):
    plugin = vec_plugin
    assert (
        plugin.parent(
            "Exact implementation parent /work/worker_reviewer19/output/predict.py; "
            "donor /work/worker_reviewer16/output/predict.py"
        )
        == 19
    )
    assert plugin.parent("Copy /materials/baseline/predict.py") == 0
    assert plugin.parent("No exact parent here") == "unknown"
    assert (
        plugin.parent("Compare /work/worker_reviewer1/output and /work/worker_reviewer2/output")
        == "unknown"
    )
    boards = ["T2:embryo:val_interp", "T2:heart:val_extrap", "T2:heart:val_interp"]
    assert plugin.changed_boards(
        "Change ONLY embryo expression, leaving both heart branches untouched.", boards
    ) == [boards[0]]
    assert plugin.changed_boards(
        "Test support for heart extrapolation. Change only random uniforms.", boards
    ) == [boards[1]]
    assert plugin.changed_boards("Explore both embryo and heart.", boards) is None
    run_dir, out_dir = tmp_path / "run", tmp_path / "out"
    run_dir.mkdir()
    out_dir.mkdir()
    assert plugin.audit(run_dir, out_dir)["applicable"] is False


@pytest.mark.parametrize("task", ["T1", "T2", "T3"])
@pytest.mark.parametrize("legacy", [False, True], ids=["mixed-status", "legacy-missing"])
def test_vec_final_implementation_counts_and_columns(tmp_path, vec_plugin, task, legacy):
    root, out = tmp_path / "run", tmp_path / "audit"
    out.mkdir()
    states = ["as_planned", "deviated", "incomplete", "error"]
    history = []
    for number in range(1, 6):
        candidate = {
            "number": number,
            "accepted": False,
            "instruction": "Exact parent /materials/baseline.",
            "evaluation": {"score": None, "metrics": {"rows": []}},
            "review": {"verdict": "revise", "feedback": "Final review"},
        }
        if not legacy and number <= 4:
            candidate["review"]["implementation"] = states[number - 1]
        history.append(candidate)
    # Baseline 0 has no experimental implementation review and is not a missing experiment.
    baseline = {
        **history[-1],
        "number": 0,
        "review": {"implementation": "error"},
    }
    put(
        root / "result.json",
        {
            "task": task.lower() + "_p3",
            "baseline": baseline,
            "history": history,
        },
    )
    # Earlier attempts and stale pair files must not replace the final stored review.
    put(root / "work/worker_reviewer1/review.json", {"implementation": "error"})
    put(root / "work/worker_reviewer5/review.json", {"implementation": "as_planned"})
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    report = vec_plugin.audit(root, out)
    counts = {state: 0 if legacy else 1 for state in states}
    counts["missing"] = 5 if legacy else 1
    assert report["implementation_counts"] == counts
    assert sum(counts.values()) == 5
    experiments = {e["number"]: e for e in report["experiments"]}
    assert experiments[0]["implementation"] == "—"
    for number in range(1, 6):
        expected = states[number - 1] if not legacy and number <= 4 else "missing"
        assert experiments[number]["implementation"] == expected
    if task == "T2":
        assert [e["implementation"] for e in report["paired_experiments"]] == [
            e["implementation"] for e in report["experiments"]
        ]
    markdown = (out / "report.md").read_text()
    summary = "Implementation (final review; 5 experiments, baseline 0 excluded)"
    assert summary in markdown.splitlines()[2]
    assert "| Implementation |" in markdown
    assert f"missing {counts['missing']}" in markdown.splitlines()[2]
    assert "| 5 | 0 | missing |" in markdown
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("task", ["T1", "T2", "T3"])
@pytest.mark.parametrize("legacy", [False, True])
def test_vec_structured_parent_priority_and_legacy_fallback(tmp_path, vec_plugin, task, legacy):
    root, out = tmp_path / "run", tmp_path / "audit"
    out.mkdir()
    def record(number):
        rows = [
            {"replicate_id": seed, "training_seed": seed, "generation_seed": seed,
             "scorer_seed": seed, "metric": float(number)}
            if task == "T1" else {"board": f"{task}:example", "seed": seed, "score": float(number)}
            for seed in (0, 1)
        ]
        return {
            "number": number, "accepted": True,
            "instruction": "Exact parent /materials/baseline.",
            "evaluation": {"score": float(number), "metrics": {"rows": rows}},
            "review": {"verdict": "approve", "implementation": "as_planned"},
        }
    first, second = record(1), record(2)
    if legacy:
        second["instruction"] = "Implementation parent is /work/worker_reviewer1/output."
    else:
        first["parent"], second["parent"] = 0, 1
    put(root / "result.json", {
        "task": task.lower() + "_p3", "baseline": record(0), "history": [first, second]
    })
    # A conflicting legacy override must not replace a structured field.
    report = vec_plugin.audit(root, out, {"parents": {"2": 0}} if not legacy else {})
    for key in ("experiments", "paired_experiments"):
        if key in report:
            entry = next(e for e in report[key] if e["number"] == 2)
            assert entry["parent"] == 1
            assert entry.get("resolved_parent", 1) == 1
    lineage = next(e for e in report["candidate_lineage"]["candidates"] if e["number"] == 2)
    assert lineage["parent_chain"] == [2, 1, 0]


@pytest.mark.parametrize("value", [None, True, "1", -1])
def test_invalid_recorded_parent_does_not_fall_back_to_text(vec_plugin, value):
    resolver = vec_plugin._sibling("t2_audit")
    assert resolver.recorded_parent({
        "number": 2, "parent": value, "instruction": "Exact parent /materials/baseline."
    }) == "unknown"


def vec_candidate(number, scores, instruction="", accepted=True):
    boards = ["T2:embryo:val_interp", "T2:heart:val_extrap"]
    return {
        "number": number,
        "accepted": accepted,
        "instruction": instruction,
        "evaluation": {
            "score": statistics.mean(scores),
            "metrics": {
                # Deliberately reversed: pairing must use keys, not row order.
                "rows": [
                    {"board": board, "seed": seed, "score": score + offset}
                    for seed, score in reversed(list(enumerate(scores)))
                    for board, offset in zip(boards, [-1, 1], strict=True)
                ]
            },
        },
    }


@pytest.mark.parametrize("layout", ["legacy", "jsonl"])
def test_vec_lineage_paired_best_ancestry_excerpts_and_readonly(tmp_path, vec_plugin, layout):
    root, out = tmp_path / "run", tmp_path / "audit"
    out.mkdir()
    baseline = vec_candidate(0, [0, 0, 0])
    history = [
        vec_candidate(
            1,
            [9.8, 10, 10.1],
            "Exact parent /materials/baseline. "
            "Change only heart extrapolation expression by replacing local drift.",
        ),
        vec_candidate(2, [9, 9, 9], "Exact parent /work/worker_reviewer1/output/predict.py."),
        vec_candidate(3, [9], "No specified ancestry or component."),
        vec_candidate(
            4,
            [10, 10, 10],
            "Test a hybrid: keep exact labels | use local fallback for other rows. "
            "Exact parent /work/worker_reviewer2/output/predict.py. "
            "Change only heart extrapolation expression.",
        ),
        vec_candidate(5, [20, 20, 20], accepted=False),
    ]
    put(root / "result.json", {"baseline": baseline, "history": history})
    agent = root / "agents" / ("worker_1" if layout == "legacy" else "worker_reviewer1-worker")
    put(agent / "host" / ("request.json" if layout == "legacy" else "request.jsonl"), {"number": 1})
    method = root / "work/worker_reviewer2/output/METHOD.md"
    method.parent.mkdir(parents=True)
    method.write_text("# Method\n\nChange only embryo geometry by replacing the rotation.\n")
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    report = vec_plugin.audit(root, out)
    view = report["candidate_lineage"]
    assert view["best_number"] == 4  # Rejected high score does not rank.
    assert view["indistinguishable"] == [1, 4]
    assert "ddof=1" in view["criterion"] and "not a significance test" in view["criterion"]
    entries = {e["number"]: e for e in view["candidates"]}
    assert set(entries) == {0, 1, 2, 3, 4}  # Includes the accepted baseline.
    assert entries[4]["parent_chain"] == [4, 2, 1, 0]
    assert "local fallback" in entries[4]["component_change"]
    assert "Change only heart" in entries[4]["component_change"]
    assert entries[1]["changed_boards"] == ["T2:heart:val_extrap"]
    assert entries[1]["component_change"].startswith("Change only heart")
    assert entries[1]["component_source"] == "instruction"
    assert entries[2]["changed_boards"] == ["T2:embryo:val_interp"]
    assert entries[2]["component_change"] == (
        "Change only embryo geometry by replacing the rotation."
    )
    assert entries[2]["component_source"] == "work/worker_reviewer2/output/METHOD.md"
    assert entries[3]["parent_chain"] == [3, "unknown"]
    assert entries[3]["component_change"] == entries[3]["changed_boards"] == "unknown"
    paired = entries[1]["paired_to_best"]
    assert paired["n"] == 3  # Three draws, not six independent board rows.
    assert paired["mean"] == pytest.approx(statistics.mean([-0.2, 0, 0.1]))
    assert paired["sample_sd"] == pytest.approx(statistics.stdev([-0.2, 0, 0.1]))
    assert entries[2]["indistinguishable"] is False
    assert entries[2]["comparison_reason"] == "Mean +/- sample SD excludes 0"
    assert entries[3]["indistinguishable"] is None
    assert not entries[3]["paired_to_best"]["complete_pairing"]
    markdown = (out / "report.md").read_text()
    assert "mean +/- sample SD includes 0 (descriptive only): [1, 4]" in markdown
    assert "Indistinguishable" not in markdown
    assert "4 -> 2 -> 1 -> 0" in markdown and "METHOD.md" in markdown
    assert "exact labels \\| use local fallback" in markdown
    assert before == {
        p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()
    }


@pytest.mark.parametrize("missing_score", [False, True])
def test_vec_lineage_insufficient_evidence_is_unknown(tmp_path, vec_plugin, missing_score):
    root, out = tmp_path / "run", tmp_path / "audit"
    out.mkdir()
    candidate = vec_candidate(1, [10])
    if missing_score:
        candidate["evaluation"]["score"] = None
    put(root / "result.json", {"history": [candidate]})
    view = vec_plugin.audit(root, out)["candidate_lineage"]
    assert view["indistinguishable"] == []
    entry = view["candidates"][0]
    assert entry["indistinguishable"] is None
    assert entry["paired_to_best"]["sample_sd"] is None
    assert ("no scored" if missing_score else "Fewer than two") in entry["comparison_reason"]
