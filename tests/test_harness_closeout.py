"""Offline closeout regressions: native timing, anomalies, polling and boundaries."""

import json

import pytest

from researchrelay.harness.plugins import closeout
from researchrelay.harness.plugins.generic import audit


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def jsonl(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(v) + "\n" for v in values))


def native(call, phase, second, **data):
    return {
        "id": f"{call}-{phase}",
        "timestamp": f"2026-01-01T00:00:{second:06.3f}Z",
        "customType": "research_model_call",
        "data": {"instance_id": "worker-1", "call_id": call, "phase": phase, **data},
    }


def session(path, events, *, provider="one"):
    jsonl(
        path,
        [
            {"type": "session", "id": "session-1", "cwd": "/work/worker_reviewer1"},
            {"type": "model_change", "id": "model", "provider": provider},
            *events,
        ],
    )


def test_native_latency_failures_dedup_overlap_and_interrupt(tmp_path):
    run, peer, out = tmp_path / "run", tmp_path / "peer", tmp_path / "out"
    out.mkdir()
    path = run / "sessions/worker_reviewer1-worker/worker.jsonl"
    entries = [
        native("a", "start", 0),
        native("a", "end", 10, outcome="error"),
        native("b", "start", 20),
        native("b", "end", 24, outcome="success"),
        native("c", "start", 30),
        native("c", "end", 32, outcome="success"),
        native("unfinished", "start", 40),
    ]
    trajectory = []
    for i, error in enumerate(
        [
            "400 maximum context length 123",
            "400 maximum context length 456",
            "Connection error",
            "Harness provider budget or deadline exhausted",
        ]
    ):
        message = {
            "role": "assistant",
            "stopReason": "error",
            "errorMessage": error,
            "timestamp": 1767225600000 + i * 1000,
        }
        trajectory.append({"type": "message_end", "message": message})
    jsonl(run / "agents/worker_reviewer1-worker/logs/trajectory.jsonl", trajectory)
    session(path, entries)
    # Copied native history is counted once even through a second physical path.
    copy = run / "sessions/worker_reviewer1-worker/copied_worker.jsonl"
    copy.write_bytes(path.read_bytes())
    session(
        peer / "sessions/worker_reviewer1-worker/worker.jsonl",
        [
            native("peer", "start", 2),
            native("peer", "end", 8, provider="one"),
            native("boundary", "start", 10),
            native("boundary", "end", 20, provider="one"),
            native("different", "start", 30),
            native("different", "end", 32, provider="other"),
        ],
    )
    put(run / "state.json", {"status": "interrupted", "pending_experiments": [{"number": 1}]})
    jsonl(
        run / "events.jsonl",
        [
            {"type": "experiment_dispatch", "experiment": 1},
            {"type": "run_interrupt", "error": {"message": "Budget exhausted"}},
        ],
    )
    report = audit(run, out, {"comparison_runs": [str(peer)], "frozen_package": str(run)})
    latency = report["model_latency"]
    assert latency["roles"]["worker"] == {"n": 3, "mean": 16 / 3, "median": 4, "p90": 10, "max": 10}
    assert len(latency["unpaired_starts"]) == 1
    assert latency["overlap_by_role"]["worker"]["overlap"]["n"] == 1
    assert latency["overlap_by_role"]["worker"]["no_overlap"]["n"] == 2
    assert latency["overlap_by_provider"]["one"]["overlap"]["n"] == 1
    assert [c["other_run_overlap"] for c in latency["requests"]] == [1, 0, 0]
    errors = report["anomalies"]["provider_errors"]
    assert [e["count"] for e in errors] == [2, 1]
    assert len(report["anomalies"]["host_errors"]) == 1
    assert errors[0]["first"] == "2026-01-01T00:00:00+00:00"
    assert errors[0]["last"] == "2026-01-01T00:00:01+00:00"
    assert report["anomalies"]["interruptions"][0]["unfinished_experiments"] == [1]
    top = report["anomalies"]["top_experiments"][0]
    assert top == {"number": 1, "requests": 4, "share_of_all_requests": 1}
    assert "Budget exhausted" in (out / "report.md").read_text()
    missing = closeout.audit(
        run, {"roles": {}}, {"comparison_runs": [str(tmp_path / "missing")]}, {}
    )
    assert missing["model_latency"]["comparison_sources"][0]["status"] == "unavailable"
    assert missing["model_latency"]["overlap_by_role"]["worker"]["comparison_unavailable"]["n"] == 3


def test_polling_scoped_by_launch_and_experiment_sleep_and_paths(tmp_path):
    run = tmp_path / "run"
    events = []
    for launch in ("first", "second"):
        events.append({"type": "role_launch", "instance_id": launch})
        for i, (tool, args) in enumerate(
            [
                ("bash_jobs", {"action": "status", "job_id": "job"}),
                ("bash_jobs", {"action": "status", "job_id": "job"}),
                ("bash_jobs", {"action": "list"}),
                ("gpu_status", {"job_id": "gpu"}),
                ("gpu_status", {"job_id": "gpu"}),
                ("gpu_status", {"job_id": "gpu"}),
                ("gpu_status", {}),
                ("bash", {"command": "echo waiting; sleep 20; tail log"}),
                ("write", {"path": "/work/worker_reviewer1/file"}),
                ("edit", {"path": "/work/worker_reviewer2/file"}),
                ("read", {"path": "/materials/host/request.jsonl"}),
                ("read", {"path": "/opt/harness/config.py"}),
                ("write", {"path": "/materials/host/request.jsonl"}),
            ]
        ):
            events.extend(
                [
                    {
                        "type": "tool_execution_start",
                        "toolCallId": str(i),
                        "toolName": tool,
                        "args": args,
                    },
                    {
                        "type": "tool_execution_end",
                        "toolCallId": str(i),
                        "toolName": tool,
                        "durationMs": 1500,
                    },
                ]
            )
    agent = run / "agents/worker"
    put(agent / "host/role.json", {"role": "worker"})
    jsonl(agent / "host/request.jsonl", [{"number": 1, "workspace": "/work/worker_reviewer1"}])
    jsonl(agent / "logs/trajectory.jsonl", events)
    out = tmp_path / "out"
    out.mkdir()
    report = audit(run, out, {"frozen_package": str(run)})
    (experiment,) = report["waiting"]["experiments"]
    polls = [
        (job["tool"], job["launch"], job["job_id"], job["status_calls"])
        for job in experiment["jobs"]
    ]
    assert polls == [
        ("bash_jobs", "first", "job", 2),
        ("gpu_status", None, "gpu", 6),
        ("bash_jobs", "second", "job", 2),
    ]
    assert report["waiting"]["all_gpu_status_calls"] == 2
    assert report["waiting"]["sleep_bash_calls"] == 2
    assert report["waiting"]["sleep_seconds"] == 3
    row = report["role_boundaries"]["roles"]["worker"]
    assert row["outside_write_calls"] == 2
    assert row["outside_writes"][0]["paths"] == ["/work/worker_reviewer2/file"]
    assert row["harness_access_calls"] == 2
    assert report["model_latency"]["status"] == "unavailable"


def test_audit_leaves_malformed_gpu_status_ids_to_tool_error_accounting(tmp_path):
    run = tmp_path / "run"
    agent = run / "agents/worker"
    put(agent / "host/role.json", {"role": "worker"})
    events = []
    for i, args in enumerate([{}, {"job_id": "gpu"}, {"job_id": ""}, {"job_id": ["gpu"]}]):
        call = {"toolName": "gpu_status", "toolCallId": str(i)}
        events.extend([
            {**call, "type": "tool_execution_start", "args": args},
            {**call, "type": "tool_execution_end", "isError": i >= 2},
        ])
    jsonl(agent / "logs/trajectory.jsonl", events)
    report = audit(run, tmp_path / "audit")
    assert report["totals"]["tool_errors"] == 2
    waiting = report["waiting"]
    assert waiting["all_gpu_status_calls"] == 1
    (group,) = waiting["experiments"]
    assert [(job["job_id"], job["status_calls"]) for job in group["jobs"]] == [("gpu", 1)]


def test_boundaries_exclude_only_the_roles_recorded_response(tmp_path):
    run = tmp_path / "run"
    reviewer = run / "agents/worker_reviewer1-reviewer"
    protected_path = "/pi/review.json"
    put(reviewer / "host/role.json", {"role": "experiment_reviewer"})
    jsonl(
        reviewer / "host/request.jsonl",
        [{"workspace": "/work/worker_reviewer1", "response_path": protected_path}],
    )
    jsonl(
        reviewer / "logs/trajectory.jsonl",
        [
            {
                "type": "tool_execution_start",
                "toolCallId": "review",
                "toolName": "write",
                "args": {"path": "/pi/./review.json"},
            },
            {
                "type": "tool_execution_start",
                "toolCallId": "extra",
                "toolName": "bash",
                "args": {"command": "echo x >/pi/review.json.extra"},
            },
        ],
    )
    roles = closeout.boundaries(closeout.tool_calls(run))["roles"]
    assert roles["experiment_reviewer"]["outside_write_calls"] == 1
    assert roles["experiment_reviewer"]["outside_writes"][0]["paths"] == [
        "/pi/review.json.extra"
    ]


def test_background_bash_counts_recorded_jobs_separately_from_tool_errors(tmp_path):
    run, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    instance = "worker_reviewer1-worker"
    agent = run / "agents" / instance
    put(agent / "host/role.json", {"role": "worker"})
    put(run / "agents/planner/host/role.json", {"role": "planner"})
    events = []
    for i, state in enumerate(("completed", "failed", "cancelled", "missing", "rejected")):
        events.extend(
            [
                {
                    "type": "tool_execution_start",
                    "toolCallId": str(i),
                    "toolName": "bash",
                    "args": {"background": state != "completed", "command": "python check.py"},
                },
                {
                    "type": "tool_execution_end",
                    "toolCallId": str(i),
                    "toolName": "bash",
                    "isError": state == "rejected",
                    "result": (
                        {}
                        if state == "rejected"
                        else {"structuredContent": {"status": "running", "job_id": f"bg-{state}"}}
                    ),
                },
            ]
        )
    jsonl(agent / "logs/trajectory.jsonl", events)
    session(
        run / "sessions" / instance / "worker.jsonl",
        [
            {
                "type": "custom_message",
                "id": str(i),
                "customType": "async_bash_result",
                "details": {"job_id": f"bg-{state}", "state": state},
            }
            for i, state in enumerate(("completed", "failed", "cancelled", "failed"))
        ],
    )
    # The same job ID in an unrelated instance does not supply the missing outcome.
    session(
        run / "sessions/planner/planner.jsonl",
        [
            {
                "type": "custom_message",
                "id": "other",
                "customType": "async_bash_result",
                "details": {"job_id": "bg-missing", "state": "completed"},
            }
        ],
    )
    report = audit(run, out)
    assert report["totals"]["tool_errors"] == 1
    counts = report["background_bash"]["roles"]
    assert counts["worker"] == {
        "started": 4,
        "completed": 1,
        "failed": 1,
        "cancelled": 1,
        "outcome_unavailable": 1,
    }
    assert not any(counts["planner"].values())
    assert "| worker | 4 | 1 | 1 | 1 | 1 |" in (out / "report.md").read_text()


def test_unavailable_native_and_interruption_evidence(tmp_path):
    run, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    put(run / "state.json", {"status": "interrupted", "pending_experiments": [{"number": 7}]})
    report = audit(run, out, {"frozen_package": str(run)})
    assert report["timing_source"] == "unavailable" and not report["stages"]
    assert report["model_latency"]["status"] == "unavailable"
    assert report["anomalies"]["interrupt_status"] == "unavailable"
    assert report["waiting"]["status"] == "unavailable"
    assert report["background_bash"]["status"] == "unavailable"
    assert report["anomalies"]["pending_experiments"] == [7]
    assert report["role_boundaries"]["status"] == "unavailable"


@pytest.mark.parametrize(
    ("error", "category"),
    [
        ("400 bad request", "http400"),
        ("Connection error.", "connection_error"),
        ("Some other error", "Some other error"),
    ],
)
def test_error_categories(error, category):
    assert closeout.error_category(error) == category


def test_static_writes_do_not_count_read_open():
    assert closeout.write_paths("bash", {"command": "python -c \"open('/foo', 'r')\""}) == []
    assert closeout.write_paths("bash", {"command": "echo x >/tmp/x; cp /a /b"}) == ["/tmp/x", "/b"]
    assert closeout.write_paths("bash", {"command": "echo x >/dev/null"}) == []
    assert closeout.summary([]) == {"n": 0, "mean": None, "median": None, "p90": None, "max": None}


@pytest.mark.parametrize("with_calls", [False, True])
def test_resumed_native_history_uses_current_rpc_starts(tmp_path, with_calls):
    run = tmp_path / "run"
    put(run / "state.json", {"continuation": {"source": str(tmp_path / "old")}})
    message = {
        "role": "assistant",
        "stopReason": "error",
        "errorMessage": "Harness provider budget or deadline exhausted",
        "timestamp": 1767225603000,
    }
    session(
        run / "sessions/worker_reviewer1-worker/worker.jsonl",
        [
            native("old", "start", 0),
            native("old", "end", 2),
            {
                "id": "old-error",
                "timestamp": "2026-01-01T00:00:01Z",
                "message": {"role": "assistant", "stopReason": "error", "errorMessage": "400"},
            },
            {"id": "new-error", "timestamp": "2026-01-01T00:00:03Z", "message": message},
            native("new", "start", 10),
            native("new", "end", 15),
        ],
    )
    trajectory = [{"type": "message_end", "message": message}]
    if with_calls:
        trajectory.append({"entry": native("new", "start", 10)})
    jsonl(run / "agents/worker_reviewer1-worker/logs/trajectory.jsonl", trajectory)
    report = closeout.native_requests(run, {})
    assert [r["call_id"] for r in report["requests"]] == (["new"] if with_calls else [])
    (error,) = report["errors"]
    assert error["error"] == message["errorMessage"]
    assert error["timestamp"] == "2026-01-01T00:00:03+00:00"
