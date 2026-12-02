"""Synthetic stored evidence only: no model, candidate execution, truth or live scheduler."""

import importlib.util
import json
import os
import statistics
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy import sparse

from researchrelay.harness.audit import run_audit
from researchrelay.harness.plugins import closeout
from researchrelay.harness.plugins.generic import audit


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def jsonl(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(v) + "\n" for v in values))


def load(relative):
    spec = importlib.util.spec_from_file_location(
        Path(relative).stem, Path(__file__).parents[1] / relative
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model(call, phase, **extra):
    return {
        "entry": {
            "timestamp": "2026-01-01T00:00:01Z",
            "customType": "research_model_call",
            "data": {"call_id": call, "phase": phase, **extra},
        }
    }


def tool(call, name, args, error=False, duration=0):
    return [
        {"type": "tool_execution_start", "toolCallId": call, "toolName": name, "args": args},
        {
            "type": "tool_execution_end",
            "toolCallId": call,
            "toolName": name,
            "isError": error,
            "durationMs": duration,
        },
    ]


def test_generic_lifecycle_tools_and_denominators(tmp_path):
    root, out = tmp_path / "run", tmp_path / "audit"
    out.mkdir()
    put(root / "result.json", {"history": [{"number": 1, "attempt": 2}], "model_calls": 2})
    put(root / "runtime-config.json", {"model_calls": 10})
    agent = root / "agents/worker_reviewer1-worker"
    put(agent / "host/role.json", {"role": "worker"})
    jsonl(agent / "host/request.jsonl", [{"number": 1}, {"repair": {"feedback": "fix"}}])
    jsonl(
        root / "events.jsonl",
        [
            {
                "type": "format_correction",
                "role": "worker",
                "instance": agent.name,
                "issue": "Missing summary.",
            },
        ],
    )
    jsonl(
        agent / "logs/trajectory.jsonl",
        [
            {"type": "role_launch", "instance_id": "first"},
            {
                "type": "message_end",
                "message": {
                    "role": "system",
                    "toolsAdded": [{"name": n} for n in ("read", "bash", "bash_jobs", "lsp_hover")],
                },
            },
            model("a", "start"),
            model("a", "end", outcome="failed"),
            {"type": "auto_retry_start", "attempt": 1, "errorMessage": "overloaded", "delayMs": 10},
            model("b", "start"),
            model("b", "end", outcome="success"),
            {"type": "auto_retry_end", "success": True, "attempt": 1},
            *tool("one", "read", {"path": "file"}, True),
            *tool("two", "read", {"path": "file"}),
            *tool("three", "bash_jobs", {"action": "status"}),
            *tool("four", "bash", {"command": "sleep 2"}, duration=2000),
            {"type": "role_launch", "instance_id": "second"},
            *tool("one", "read", {"path": "file"}),
        ],
    )
    for name in ("a", "b"):
        jsonl(
            root / f"sessions/{agent.name}/{name}.jsonl",
            [
                {"type": "session", "id": "s", "timestamp": "t", "cwd": "w"},
                {"type": "compaction", "id": "comp", "tokensBefore": 100},
            ],
        )
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    report = audit(root, out)
    assert report["instances"][0]["experiment"] == 1
    assert report["formal_worker_retries"] == 2
    assert report["totals"]["requests"] == 2
    life = report["lifecycle"]
    assert life["format_corrections"][0]["reason"] == "Missing summary."
    assert [
        e.get("errorMessage") for e in life["auto_retries"] if e["type"] == "auto_retry_start"
    ] == ["overloaded"]
    assert len(life["compactions"]) == report["accounting"]["compactions"] == 1
    row = report["tool_review"]["worker"]
    assert row["tools"] == {"read": 3, "bash_jobs": 1, "bash": 1}
    assert row["errors"] == {"read": 1}
    assert row["bash_jobs"] == {"status": 1}
    assert row["instances"] == row["experiment_denominator"] == 1
    assert row["role_launches"] == 2
    assert row["repeat_extra_calls"] == 1 and row["query_denominator"] == 5
    assert row["unused_tools"] == ["lsp_hover"]
    assert row["sleep_bash_calls"] == 1 and row["sleep_seconds"] == 2
    assert report["configuration"]["status"] == "unknown"
    assert before == {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def test_audit_separates_expected_bash_nonzero_exits(tmp_path):
    root, out = tmp_path / "run", tmp_path / "audit"
    out.mkdir()
    put(root / "result.json", {"history": []})
    agent = root / "agents/worker"
    put(agent / "host/role.json", {"role": "worker"})
    cases = [
        ("diff a b", 1),
        ("cd '/work/worker 1'&&cmp a b", 1),
        ("LC_ALL=C grep needle file", 1),
        ("cd /work && FOO='a b' timeout 5s rg needle", 1),
        ("test -e absent", 1),
        ("[ -e absent ]", None),  # Pi can report the status in the result text.
        ("grep needle file", 2),
        ("false", 1),
        ("rg needle", None),  # A tool error without an exit status is still an error.
    ]
    events = []
    for i, (command, code) in enumerate(cases):
        start, end = tool(str(i), "bash", {"command": command}, error=True)
        if code is not None:
            end["result"] = {"structuredContent": {"exit_code": code}}
        elif i == 5:
            end["result"] = {"content": [{"type": "text", "text": "Command exited with code 1"}]}
        events.extend((start, end))
    jsonl(agent / "logs/trajectory.jsonl", events)

    report = audit(root, out)
    assert report["totals"]["tool_calls"] == len(cases)
    assert report["totals"]["tool_errors"] == 3
    assert report["totals"]["expected_nonzero"] == 6
    assert report["tool_review"]["worker"]["expected_nonzero"] == 6
    assert report["accounting"]["tool_review"]["worker"]["expected_nonzero"] == 6
    assert "Expected non-zero: 6" in (out / "report.md").read_text()
    assert [call["expected_nonzero"] for call in closeout.tool_calls(root)] == (
        [True] * 6 + [False] * 3
    )


def test_typed_correction_and_cumulative_resume(tmp_path):
    old, root, out = tmp_path / "old/run", tmp_path / "new/run", tmp_path / "audit"
    out.mkdir()
    for run, calls in ((old, 1), (root, 2)):
        put(run / "result.json", {"history": [{"number": 1, "attempt": 1}], "model_calls": calls})
        put(run / "runtime-config.json", {"model_calls": 8})
        agent = run / "agents/worker_reviewer1-worker"
        put(agent / "host/role.json", {"role": "worker"})
        jsonl(agent / "host/request.jsonl", [{"number": 1}])
        jsonl(
            agent / "logs/trajectory.jsonl",
            [model(str(run), "start"), model(str(run), "end", outcome="success")],
        )
        jsonl(
            run / "sessions/worker_reviewer1-worker/worker.jsonl",
            [
                {"type": "session", "id": "same", "timestamp": "t", "cwd": "w"},
                {"type": "compaction", "id": "same_compaction"},
            ],
        )
    put(
        root / "result.json",
        {
            "history": [{"number": 1, "attempt": 1}],
            "model_calls": 2,
            "continuation": {"source": str(old)},
        },
    )
    jsonl(
        root / "events.jsonl",
        [
            {
                "type": "format_correction",
                "role": "worker",
                "instance": "worker_reviewer1-worker",
                "issue": "Required field",
            }
        ],
    )
    os.utime(old / "result.json", (100, 100))
    os.utime(root / "runtime-config.json", (107, 107))
    report = audit(root, out)
    assert report["totals"]["requests"] == 1
    assert report["accounting"]["requests"] == 2
    assert report["accounting"]["model_call_budget"] == 8
    assert report["accounting"]["request_count_matches_state"]
    assert report["accounting"]["compactions"] == 1
    assert report["accounting"]["formal_worker_retries"] == 1  # Copied history is not summed.
    assert report["accounting"]["interruption_gaps"][0]["seconds"] == 7
    assert report["lifecycle"]["format_corrections"][0]["issue"] == "Required field"


def test_cli_options_private_mount_hook_and_frozen_configuration(tmp_path):
    root, frozen = tmp_path / "run", tmp_path / "frozen"
    put(root / "result.json", {"history": []})
    put(root / "runtime-config.json", {"model": "m", "cpus": 3})
    put(frozen / "runtime.template.json", {"model": "m", "cpus": 2})
    (frozen / "source-commit.txt").write_text("commit\n")
    put(root / "agents/worker/host/role.json", {"role": "worker"})
    put(
        root / "agents/worker/host/paths.json",
        {
            "paths": [
                {"source": None, "target": "/tmp", "kind": "tmpfs"},
                {"source": str(tmp_path / "private"), "target": "/inputs/data/leak"},
            ]
        },
    )
    secret = tmp_path / "private/truth.h5ad"
    secret.parent.mkdir()
    secret.write_text("DO NOT OPEN")
    plugin = tmp_path / "custom.py"
    plugin.write_text(
        "def private_paths(run, options):\n    return options['paths']\n"
        "def audit(run, out, options):\n    return {'n': options['n']}\n"
    )
    manifest = run_audit(
        root,
        [str(plugin)],
        {"generic": {"frozen_package": str(frozen)}, "custom": {"n": 4, "paths": [str(secret)]}},
    )
    generic = json.loads((Path(manifest["plugins"][0]["output"]) / "report.json").read_text())
    assert generic["private_mount_check"]["snapshot_denominator"] == 1
    assert len(generic["private_mount_check"]["violations"]) == 1
    config = generic["configuration"]
    assert config["status"] == "compared" and config["source_commit"] == "commit"
    assert config["runtime_differences"] == {"cpus": {"frozen": 2, "actual": 3}}
    assert json.loads((Path(manifest["plugins"][1]["output"]) / "report.json").read_text()) == {
        "n": 4
    }


def candidate(n, values, parent=0, accepted=True):
    rows = [
        {
            "replicate_id": f"r{i + 1}",
            "training_seed": 101 + i,
            "generation_seed": 101 + i,
            "scorer_seed": 1000 + j,
            "metric": value,
            "components": {"extra_metric": {"raw": 2 * value, "skill": value}},
        }
        for i, value in enumerate(values)
        for j in range(10)
    ]
    source = "/materials/baseline" if parent == 0 else f"/work/worker_reviewer{parent}/output"
    return {
        "number": n,
        "accepted": accepted,
        "instruction": f"Exact main parent is {source}/predict.py. Change only the support ranks.",
        "evaluation": {
            "score": statistics.mean(values),
            "metrics": {
                "headline": statistics.mean(values),
                "rows": list(reversed(rows)),
                "component_scores": {
                    "extra_metric": {"weighted_gain": 0.3 * statistics.mean(values)}
                },
            },
        },
    }


def test_t1_pairing_parent_lineage_components_and_windows(tmp_path, monkeypatch):
    root, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    values = [0.8, 1, 1.1] * 3 + [1.05]
    baseline = candidate(0, [0] * 10)
    first = candidate(1, values)
    second = candidate(2, [1] * 10, parent=1)
    rejected = candidate(3, [20] * 10, accepted=False)
    baseline_source = tmp_path / "baseline"
    put(baseline_source / "sources.json", {})
    (baseline_source / "predict.py").write_text("PAYLOAD=1\ndef predict(): return 0\n")
    baseline["candidate"] = str(baseline_source)
    for n, code in (
        (1, "PAYLOAD=1\ndef predict(): return 1\n"),
        (2, "PAYLOAD=2\ndef predict(): return 1\n"),
    ):
        path = root / f"work/worker_reviewer{n}/output/predict.py"
        path.parent.mkdir(parents=True)
        path.write_text(code)
    put(root / "result.json", {"baseline": baseline, "history": [first, second, rejected]})
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    plugin = load("examples/vec/vec_audit.py")
    monkeypatch.chdir(tmp_path)  # File plugins resolve the sibling helper without repo cwd.
    report = plugin.audit(root, out, {"half_size": 1})
    assert report["protocol"]["all_candidates_have_10_by_10_seeds"]
    entries = {e["number"]: e for e in report["experiments"]}
    gain = entries[2]["parent_gain"]
    differences = [1 - v for v in values]
    assert gain["mean"] == pytest.approx(statistics.mean(differences))
    sd = statistics.stdev(differences)
    assert gain["seed_sd"] == pytest.approx(sd)
    assert gain["ci95"] == pytest.approx(
        [
            statistics.mean(differences) - 2.262157 * sd / 10**0.5,
            statistics.mean(differences) + 2.262157 * sd / 10**0.5,
        ]
    )
    assert gain["row_denominator"] == 100 and gain["seed_denominator"] == 10
    assert gain["seeds_higher"] == sum(v > 0 for v in differences)
    assert gain["components"]["extra_metric"]["weighted_gain"] == pytest.approx(
        0.3 * (1 - statistics.mean(values))
    )
    lineage = report["candidate_lineage"]
    assert lineage["best_number"] == 2 and lineage["indistinguishable"] == [1, 2]
    entry = next(e for e in lineage["candidates"] if e["number"] == 2)
    assert entry["parent_chain"] == [2, 1, 0]
    assert entry["source_changes"]["changed"] == ["PAYLOAD"]
    assert "support ranks" in entry["component_change"]
    assert report["best_by_window"]["first"]["number"] == 1
    assert report["best_by_window"]["last"] is None  # Last experiment was rejected.
    assert report["deliveries"][0]["exists"] is False
    assert before == {
        p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()
    }


@pytest.mark.parametrize(
    "problem", ["duplicate", "missing", "nan", "unknown_parent", "both_missing", "both_wrong_seed"]
)
def test_t1_incomplete_pairing_and_unknown_parent(tmp_path, problem):
    root, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    baseline, entry = candidate(0, [0] * 10), candidate(1, [1] * 10)
    rows = entry["evaluation"]["metrics"]["rows"]
    if problem == "duplicate":
        rows.append(rows[0])
    elif problem == "missing":
        rows.pop()
    elif problem == "nan":
        rows[0]["metric"] = float("nan")
    elif problem == "both_missing":
        baseline["evaluation"]["metrics"]["rows"].pop()
        rows.pop()
    elif problem == "both_wrong_seed":
        baseline["evaluation"]["metrics"]["rows"][0]["scorer_seed"] = 9000
        rows[0]["scorer_seed"] = 9000
    else:
        entry["instruction"] = "No parent or change information"
    put(root / "result.json", {"baseline": baseline, "history": [entry]})
    report = load("examples/vec/vec_audit.py").audit(root, out)
    experiment = report["experiments"][1]
    if problem == "unknown_parent":
        assert experiment["parent"] == "unknown"
        assert not experiment["parent_gain"]["complete_pairing"]
    else:
        assert not experiment["fixed_gain"]["complete_pairing"]


@pytest.mark.parametrize("encoding", ["csr", "csc", "dense"])
def test_t1_delivery_counts_actual_positive_genes(tmp_path, encoding):
    root, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    put(root / "result.json", {"baseline": candidate(0, [0] * 10), "history": []})
    panel = tmp_path / "panel"
    genes = [f"g{i}" for i in range(101)]
    put(
        panel / "index.json",
        {"T1:test": {"genes_file": "genes.txt", "min_cells": 1, "max_cells": 3}},
    )
    (panel / "genes.txt").write_text("\n".join(genes) + "\n")
    put(
        root / "agents/worker/host/paths.json",
        {"paths": [{"source": str(panel), "target": "/inputs/data/panels"}]},
    )
    delivery = root / "delivery/r1.h5ad"
    delivery.parent.mkdir()
    matrix = sparse.csr_matrix(
        (np.ones(103), np.array([*range(100), 0, 100, 0]), np.array([0, 102, 103])), shape=(2, 101)
    )
    matrix.data[101] = 0  # Explicit zero and duplicate gene 0 in row 0.
    with h5py.File(delivery, "w") as h:
        var = h.create_group("var")
        var.attrs["_index"] = "names"
        var.create_dataset("names", data=genes, dtype=h5py.string_dtype())
        if encoding == "dense":
            h.create_dataset("X", data=matrix.toarray())
        else:
            m = matrix if encoding == "csr" else matrix.tocsc()
            x = h.create_group("X")
            x.attrs["shape"] = (2, 101)
            x.attrs["encoding-type"] = encoding + "_matrix"
            for name in ("data", "indices", "indptr"):
                x.create_dataset(name, data=getattr(m, name))
    report = load("examples/vec/vec_audit.py").audit(root, out)
    delivery = report["deliveries"][0]
    assert delivery["passed"] and delivery["shape"] == [2, 101]
    assert delivery["positive_genes_per_cell"]["below_100"] == 1
    assert delivery["positive_genes_per_cell"]["denominator"] == 2
    assert delivery["positive_genes_per_cell"]["mean"] == 50.5


def test_slurm_inference_and_unavailable(tmp_path, monkeypatch):
    module = load("examples/slurm/slurm_audit.py")
    old, run, out = tmp_path / "task-12344/run", tmp_path / "task-12345/run", tmp_path / "out"
    out.mkdir()
    put(old / "result.json", {})
    put(run / "result.json", {"continuation": {"source": str(old)}})
    monkeypatch.setattr(module.shutil, "which", lambda _: None)
    assert module.audit(run, out)["status"] == "unavailable"
    monkeypatch.setattr(module.shutil, "which", lambda _: "/bin/sacct")
    raw = (
        "JobID|State|Start|End|ElapsedRaw|AllocCPUS|TotalCPU|MaxRSS\n"
        "12344|FAILED|2026-01-01T00:00:00|2026-01-01T00:00:10|10|2|00:00:15|\n"
        "12344.batch|FAILED||||||100K\n"
        "12345|COMPLETED|2026-01-01T00:00:17|2026-01-01T00:00:30|13|2|1-00:00:01|\n"
        "12345.batch|COMPLETED||||||200K\n"
    )

    def sacct(command, **kwargs):
        assert "12344,12345" in command and kwargs["timeout"] == 30
        return subprocess.CompletedProcess(command, 0, raw, "")

    monkeypatch.setattr(module.subprocess, "run", sacct)
    report = module.audit(run, out)
    assert report["status"] == "available"
    assert report["jobs"][1]["total_cpu_seconds"] == 86401
    assert report["jobs"][0]["max_rss_kib"] == 100
    assert report["interruption_gaps"][0]["seconds"] == 7
    assert module.audit(run, out, {"job_ids": ["not-a-job"]})["status"] == "unavailable"
