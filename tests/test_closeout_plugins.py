"""Synthetic stored evidence only: no model, candidate execution, truth or live scheduler."""

import importlib.util
import json
import os
import subprocess
from pathlib import Path

from researchrelay.harness.audit import run_audit
from researchrelay.harness.builtin_audit import audit, boundaries
from researchrelay.harness.runfiles import tool_calls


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
        ("diff a b | head", 1),
        ("set -o pipefail; diff a b|head", 1),
        ("printf 'Starting\\n'\ncmp a b", 1),
        ("if true; then grep needle file; fi", 1),
        ("grep needle file", 2),
        ("false", 1),
        ("printf '; diff a b' # ; cmp a b\nfalse", 1),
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
    assert report["totals"]["tool_errors"] == 4
    assert report["totals"]["expected_nonzero"] == 10
    assert report["tool_review"]["worker"]["expected_nonzero"] == 10
    assert "tool_review" not in report["accounting"]
    assert "Expected non-zero: 10" in (out / "report.md").read_text()
    assert [call["expected_nonzero"] for call in tool_calls(root)] == [True] * 10 + [False] * 4


def test_audit_write_boundaries_separate_shell_and_python():
    calls = [
        ("codemode", {"code": "note = 'ready -> /work/peer/output; cp a /work/peer/copy'"}),
        ("codemode", {"code": "Path('/work/peer/notes').write_text('note')"}),
        ("bash", {"command": "echo note > /work/peer/log; cp file /work/peer/copy"}),
        ("bash", {"command": "python -c \"open('/work/peer/inline', 'w')\""}),
    ]
    worker = boundaries([
        {"tool": tool, "arguments": arguments, "role": "worker", "cwd": "/work/self"}
        for tool, arguments in calls
    ])["roles"]["worker"]
    assert worker["outside_write_calls"] == 3
    assert [call["paths"] for call in worker["outside_writes"]] == [
        ["/work/peer/notes"], ["/work/peer/log", "/work/peer/copy"], ["/work/peer/inline"],
    ]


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
    assert report["accounting"]["roles"] == {
        "worker": {"requests": 2, "success": 2, "failed": 0, "unfinished_requests": 0}
    }
    first = json.loads((out / "continuation/0/report.json").read_text())
    assert first["tool_review"]["worker"]["instances"] == 1
    assert report["tool_review"]["worker"]["instances"] == 1
    assert "tool_review" not in report["accounting"]["segments"][0]
    assert report["accounting"]["formal_worker_retries"] == 1  # Copied history is not summed.
    assert report["accounting"]["interruption_gaps"][0]["seconds"] == 7
    assert report["lifecycle"]["format_corrections"][0]["issue"] == "Required field"


def test_cli_options_and_private_mount_hook(tmp_path):
    root = tmp_path / "run"
    put(root / "result.json", {"history": []})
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
        {"custom": {"n": 4, "paths": [str(secret)]}},
    )
    generic = json.loads((Path(manifest["plugins"][0]["output"]) / "report.json").read_text())
    assert generic["private_mount_check"]["snapshot_denominator"] == 1
    assert len(generic["private_mount_check"]["violations"]) == 1
    assert json.loads((Path(manifest["plugins"][1]["output"]) / "report.json").read_text()) == {
        "n": 4
    }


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
