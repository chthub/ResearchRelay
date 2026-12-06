"""New dashboard: what a run's state means, what reaches the page, and the read-only server."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from researchrelay.dashboard import page
from researchrelay.dashboard.__main__ import main as dashboard_main
from researchrelay.dashboard.model import facts, gpu
from researchrelay.dashboard.model import run as views
from researchrelay.dashboard.model.health import health
from researchrelay.dashboard.profile import Profiles
from researchrelay.dashboard.registry import Registry
from researchrelay.dashboard.server import Handler
from researchrelay.dashboard.snapshot import scrub, write_snapshot

PACKAGE = Path(page.__file__).parent


@pytest.fixture(autouse=True)
def no_scheduler_queries(monkeypatch):
    monkeypatch.setattr(views, "job_state", lambda _job: None)


def state_of(**fields):
    defaults = dict(
        status="running",
        ended=False,
        goal_met=None,
        error=None,
        age_s=10.0,
        job_state=None,
        stall_after_s=900,
    )
    return health(**{**defaults, **fields})["state"]


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({}, "running"),
        ({"age_s": 901.0}, "stalled"),
        ({"age_s": 901.0, "job_state": "RUNNING"}, "stalled"),
        ({"job_state": "FAILED"}, "stalled"),
        ({"job_state": "CANCELLED by 1"}, "stalled"),
        ({"job_state": "PENDING", "age_s": None}, "queued"),
        ({"age_s": None}, "queued"),
        ({"age_s": 90000.0}, "abandoned"),
        ({"ended": True, "status": "interrupted"}, "interrupted"),
        ({"ended": True, "status": "incomplete"}, "interrupted"),
        ({"ended": True, "status": "failed"}, "failed"),
        ({"ended": True, "status": "completed", "goal_met": True}, "completed"),
        ({"ended": True, "status": "completed", "goal_met": None}, "completed"),
        ({"ended": True, "status": "completed", "goal_met": False}, "goal_missed"),
    ],
)
def test_health_states(fields, expected):
    assert state_of(**fields) == expected


def test_interrupted_reason_is_text():
    error = {"type": "AgentError", "message": "budget exhausted"}
    value = health(
        status="interrupted",
        ended=True,
        goal_met=False,
        error=error,
        age_s=None,
        job_state=None,
        stall_after_s=900,
    )
    assert value["text"] == "budget exhausted"


def test_title_keeps_first_sentence_without_paths():
    text = "Prototype: heart population continuation. Exact parent /materials/baseline/predict.py"
    assert views.title(text) == "Prototype: heart population continuation"
    assert views.title("Heart extrapolation\u3002copy /work/a/b.py") == "Heart extrapolation"
    assert views.title(None) == ""


def attempt(number, score, *, accepted=True):
    return {
        "number": number,
        "instruction": f"Experiment number {number}. Copy /work/x/predict.py",
        "candidate": f"work/worker_reviewer{number}/output",
        "accepted": accepted,
        "evaluation": {"valid": True, "score": score, "passed": False, "metrics": {}},
        "review": {"verdict": "approve", "contribution": "supported"},
    }


def write_run(
    root: Path, name="demo-123456", *, status="interrupted", task="demo_task", wrapped=False
) -> Path:
    run = root / name
    if wrapped:
        run /= "run"
    run.mkdir(parents=True)
    (run / "runtime-config.json").write_text(
        json.dumps(
            {
                "provider": "test-provider",
                "model": "test-model",
                "roles": {"worker": {"thinking": "high"}},
                "candidates": 5,
                "model_calls": 100,
                "seconds": 3600,
            }
        )
    )
    state = {
        "status": status,
        "phase": "closed",
        "history": [attempt(1, 11.0), attempt(2, 13.0)],
        "experiments": [1, 2, 3],
        "model_calls": 120,
        "elapsed_seconds": 50.0,
        "goal_met": False,
        "delivered": False,
        "selection": {},
        "error": {"type": "AgentError", "message": "stopped"},
    }
    (run / "state.json").write_text(json.dumps(state))
    (run / "task-view.json").write_text(json.dumps({"name": task}))
    if status != "running":
        (run / "result.json").write_text("{}")
    (run / "work").mkdir()
    (run / "work/baseline-evaluation.json").write_text(
        json.dumps({"valid": True, "score": 10.0, "metrics": {}})
    )
    rows = []
    stamp = "2026-11-05T00:00:00+00:00"
    for experiment, calls in ((1, 10), (2, 10), (3, 100)):
        for index in range(calls):
            common = {
                "type": "model_request",
                "experiment": experiment,
                "timestamp": stamp,
                "instance": f"worker_reviewer{experiment}-worker",
                "role": "worker",
            }
            rows.append({**common, "data": {"phase": "start", "call_id": f"{experiment}-{index}"}})
            rows.append(
                {
                    **common,
                    "cost": {"total": 0.01},
                    "data": {
                        "phase": "end",
                        "call_id": f"{experiment}-{index}",
                        "outcome": "success",
                    },
                }
            )
    (run / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return run


def test_summary_displays_checked_and_legacy_contributions(tmp_path):
    path = write_run(tmp_path, status="completed")
    claims = [
        {
            "kind": "improvement",
            "experiment": 1,
            "versus": 0,
            "status": "checked",
            "statement": "The score improved on development.",
            "checked": "Gain: 0.05",
            "checked_attempts": {"1": "execution_2", "0": "execution_1"},
            "decided_by": "command",
        },
        {
            "kind": "finding",
            "experiment": 2,
            "status": "accepted",
            "statement": "A legacy claim.",
            "decided_by": "command",
            "reason": "Legacy reason",
        },
    ]
    state = json.loads((path / "state.json").read_text())
    state["contributions"] = claims
    for name in ("state.json", "result.json"):
        (path / name).write_text(json.dumps(state))
    run = Registry([tmp_path], []).scan()[0]
    assert views.summary(run, Profiles())["result"]["contributions"] == claims


def live_dashboard_run(root: Path, size: int, event_count: int):
    path = write_run(root, "live", status="running")
    state = json.loads((path / "state.json").read_text())
    state.update(experiments=list(range(1, size + 1)), history=[attempt(1, 11.0)])
    (path / "state.json").write_text(json.dumps(state))
    rows = []
    for n in range(1, size + 1):
        for role, suffix, scope in (
            ("worker", "worker", "work"),
            ("experiment_reviewer", "reviewer", "result"),
        ):
            inst = f"worker_reviewer{n}-{suffix}"
            host = path / "agents" / inst / "host"
            host.mkdir(parents=True)
            (host / "role.json").write_text(json.dumps({"role": role}))
            (host / "request.jsonl").write_text(json.dumps({"number": n, "scope": scope}) + "\n")
            sessions = path / "sessions" / inst
            sessions.mkdir(parents=True)
            (sessions / "worker.jsonl").write_text(
                '{"type":"message","timestamp":"2026-11-05T00:01:00Z",'
                '"message":{"role":"assistant","content":[],"usage":{"totalTokens":10}}}\n'
            )
        for stage in ("assumption", "scoring"):
            rows.extend(
                {"type": f"{stage}_{kind}", "experiment": n, "timestamp": f"2026-11-05T00:0{i}:00Z"}
                for i, kind in enumerate(("start", "end"))
            )
    for i in range(event_count - len(rows)):
        n = (i // 2) % size + 1
        rows.append(
            {
                "type": "model_request",
                "experiment": n,
                "instance": f"worker_reviewer{n}-worker",
                "role": "worker",
                "timestamp": "2026-11-05T00:00:00Z",
                "cost": {"total": 0.01},
                "data": {"phase": "end" if i % 2 else "start", "outcome": "success"},
            }
        )
    (path / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return Registry([root], []).scan()[0]


def append_dashboard_event(run, event):
    with (run.path / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(event) + "\n")


def test_live_refresh_preserves_facts_summary_and_timeline(tmp_path, monkeypatch):
    run = live_dashboard_run(tmp_path, 4, 80)
    for path in run.path.rglob("*"):
        os.utime(path, (100, 100))
    monkeypatch.setattr(views.time, "time", lambda: 200.0)
    run.facts()
    append_dashboard_event(
        run, {"type": "scoring_end", "experiment": 2, "timestamp": "2026-11-05T00:03:00Z"}
    )
    os.utime(run.path / "events.jsonl", (110, 110))
    request = run.role_root / "worker_reviewer2-worker/host/request.jsonl"
    with request.open("a") as stream:
        stream.write('{"attempt": 1, "repair_round": 1}\n')
    os.utime(request, (110, 110))
    # Byte-level expectations captured before optimizing, with clock and paths pinned.
    summary = views.summary(run, Profiles())
    # Compare the legacy fields; status and findings are checked separately.
    for row in summary["experiments"]:
        for key in ("baseline_relation", "kind", "review_status"):
            del row[key]
    timeline = views.timeline(run, Profiles())
    for row in timeline["experiments"]:
        del row["kind"]
    facts = run.facts()
    legacy_fields = {"kind", "review_status", "study_question", "conclusion", "statement",
                     "reported_metrics"}
    facts = {**facts, "experiments": [
        {k: v for k, v in row.items() if k not in legacy_fields} for row in facts["experiments"]
    ]}
    values = (facts, summary, timeline)
    assert [
        hashlib.sha256(json.dumps(value).replace(str(tmp_path), "<run-root>").encode()).hexdigest()
        for value in values
    ] == [
        "db43d2c114ed2b0e6f5f628efd2c9c2fcea764ead308015d025d20cdee7fab26",
        "1d7a7e0eaaf249c8d532af7feb73209dda0b974b09f60c90848da09381395176",
        "b1a6fc31558ea2095256e3c12cabc6206a60ed155fa7a2ed7320c24551054955",
    ]


def test_dashboard_reads_host_only_role_journal(tmp_path):
    run = live_dashboard_run(tmp_path, 1, 6)
    host = run.role_root / "worker_reviewer1-worker/host"
    mount = {"target": "/work", "source": str(run.path / "work"), "mode": "ro", "kind": "bind"}
    (host / "paths.json").write_text(json.dumps({"paths": [mount]}))
    with (host / "request.jsonl").open("a") as log:
        log.write('{"instruction": "Compare the baselines."}\n')
    roles = run.facts()["roles"]
    (worker,) = [role for role in roles if role["id"] == "worker_reviewer1-worker"]
    assert worker["request"]["instruction"] == "Compare the baselines."
    assert views.path_profile(run, worker, {}) == {"paths": [mount], "path_source": "recorded"}


def test_live_refresh_groups_events_once(tmp_path, monkeypatch):
    run = live_dashboard_run(tmp_path, 8, 160)
    run.facts()
    append_dashboard_event(run, {"type": "model_request", "experiment": 1})
    calls = 0
    original = facts.experiment_number

    def count(event):
        nonlocal calls
        calls += 1
        return original(event)

    monkeypatch.setattr(facts, "experiment_number", count)
    run.facts()
    assert calls <= 161


def test_event_list_shows_planner_wait_and_text(tmp_path):
    write_run(tmp_path)
    run = Registry([tmp_path], []).scan()[0]
    append_dashboard_event(run, {"type": "planning_end", "experiments": [1]})
    append_dashboard_event(run, {"type": "planning_end", "experiments": [], "wait": True})
    append_dashboard_event(
        run,
        {
            "type": "planning_end",
            "experiments": [],
            "wait": True,
            "text": "Waiting for Study 1.",
        },
    )
    admitted, empty, text = run.events.page()["events"][-3:]
    assert "wait" not in admitted
    assert empty["wait"] is True and empty["text"] is None
    assert text["wait"] is True and text["text"] == "Waiting for Study 1."


def test_event_list_shows_review_trigger_when_recorded(tmp_path):
    run = live_dashboard_run(tmp_path, 1, 1)
    append_dashboard_event(run, {"type": "review_start", "experiment": 1})
    append_dashboard_event(run, {"type": "review_end", "experiment": 1, "trigger": "parent"})
    start, end = run.events.page()["events"][-2:]
    assert "trigger" not in start
    assert end["trigger"] == "parent"


@pytest.fixture
def continuation_chain(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    paths = []
    for index, name in enumerate(("demo-100001", "demo-100002", "demo-100003", "demo-100004")):
        path = write_run(old if index == 0 else new, name, wrapped=True)
        state = json.loads((path / "state.json").read_text())
        if index:
            parent = paths[0] if index < 3 else paths[2]
            previous = 120 if index < 3 else 240
            previous_elapsed = 50 if index < 3 else 100
            state["continuation"] = {
                "source": str(parent),
                "previous_model_calls": previous,
                "previous_elapsed_seconds": previous_elapsed,
            }
            state["model_calls"] = previous + (0 if index == 1 else 120)
            state["elapsed_seconds"] = previous_elapsed + (2 if index == 1 else 50)
        if index == 3:
            state.update(status="completed", goal_met=True, error=None)
        (path / "state.json").write_text(json.dumps(state))
        runtime = json.loads((path / "runtime-config.json").read_text())
        runtime["auth_file"] = f"/private/agent-test-{index}/auth.json"
        (path / "runtime-config.json").write_text(json.dumps(runtime))
        events: list[dict] = [
            json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()
        ]
        if index == 1:
            events = [{"type": "run_resume"}]
        for event in events:
            event["timestamp"] = f"2026-11-05T0{index}:00:00+00:00"
            if "data" in event:
                event["data"]["call_id"] = f"{name}:{event['data']['call_id']}"
        if index == 0:
            events.extend(
                {
                    "type": f"scoring_{phase}",
                    "experiment": 2,
                    "timestamp": f"2026-11-05T00:{minute}:00+00:00",
                }
                for phase, minute in (("start", "01"), ("end", "02"))
            )
        (path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        paths.append(path)
    return Registry([old, new], []), paths


def test_continuation_groups_across_directories_and_keeps_segment_access(continuation_chain):
    registry, paths = continuation_chain
    runs = registry.scan()
    assert len(runs) == 1
    run = runs[0]
    assert (run.name, run.path, run.job) == ("demo-100001", paths[-1], "100004")
    assert len(run.segments) == 4
    assert registry.get(run.name) is run
    assert registry.get(run.name, segment=True).path == paths[0]
    # Ancestors are discovered even when only the newer output directory is supplied.
    assert Registry([paths[-1].parent.parent], []).scan()[0].name == run.name
    assert views.card(run, Profiles())["health"]["state"] == "completed"
    state = json.loads((paths[-1] / "state.json").read_text())
    state["status"] = "failed"
    (paths[-1] / "state.json").write_text(json.dumps(state))
    assert views.card(run, Profiles())["health"]["state"] == "failed"


def test_continuation_segments_show_local_requests_and_dead_branch(continuation_chain):
    registry, _ = continuation_chain
    summary = views.summary(registry.scan()[0], Profiles())
    rows = summary["segments"]
    assert [r["job"] for r in rows] == ["100001", "100002", "100003", "100004"]
    assert [r["requests"] for r in rows] == [120, 0, 120, 120]
    assert [r["dead_branch"] for r in rows] == [False, True, False, False]
    assert [r["account"] for r in rows] == [f"agent-test-{i}" for i in range(4)]
    assert [r["source"] for r in rows] == [None, "demo-100001", "demo-100001", "demo-100003"]
    assert all(r["start"] and r["end"] for r in rows)
    assert rows[1]["error"] == "stopped" and rows[-1]["latest"]
    assert "/private/" not in json.dumps(summary) and "auth.json" not in json.dumps(summary)


def test_continuation_aggregates_without_counting_inherited_state_or_sessions_twice(
    continuation_chain,
):
    registry, paths = continuation_chain
    # A native reviewer conversation is copied on resume, retaining its session identity.
    for path, count in ((paths[0], 1), (paths[-1], 2)):
        base = path / "agents/reviewer"
        (base / "host").mkdir(parents=True)
        (base / "host/role.json").write_text(json.dumps({"role": "experiment_reviewer"}))
        (base / "host/request.json").write_text(json.dumps({"number": 2}))
        sessions = base / "pi-home/sessions"
        sessions.mkdir(parents=True)
        entries: list[dict] = [{"type": "session", "id": "shared-reviewer"}]
        entries.extend(
            {
                "type": "message",
                "timestamp": f"2026-11-05T0{i}:00:00+00:00",
                "message": {"role": "assistant", "content": [], "usage": {"totalTokens": 10}},
            }
            for i in range(count)
        )
        (sessions / "review.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
    run = registry.scan()[0]
    summary = views.summary(run, Profiles())
    assert summary["cost"] == {"usd": pytest.approx(3.6), "requests": 360}
    assert summary["clock"]["elapsed_s"] == views.card(run, Profiles())["elapsed_s"] == 152
    assert summary["budget"]["model_calls"]["used"] == views.card(run, Profiles())["calls"] == 360
    assert len(summary["experiments"]) == 3
    timeline = views.timeline(run, Profiles())
    assert next(e for e in timeline["experiments"] if e["n"] == 2)["score_at"] == views.timestamp(
        "2026-11-05T00:02:00+00:00"
    )
    assert sum(r["calls"] for r in run.facts()["roles"]) == 2
    assert sum(r["tokens"] for r in run.facts()["roles"]) == 20
    assert views.usage_view(run)["including_sources"]["totals"]["requests"] == 360
    assert run.events.page()["kinds"]["model_request"] == 720
    assert registry.get(run.name, segment=True).events.page()["kinds"]["model_request"] == 240
    latest = registry.get("demo-100004", segment=True)
    assert [r["id"] for r in latest.facts()["roles"]] == ["reviewer"]
    assert views.usage_view(latest)["sources"] == 0


def test_superseded_branch_is_visible_without_changing_current_experiments(continuation_chain):
    registry, paths = continuation_chain
    gpu_events(paths[0], "shared", 2, ("succeeded", "00:15:00"))
    gpu_events(paths[1], "shared", 2, ("failed", "01:04:00"))
    for path, state in ((paths[0], "succeeded"), (paths[1], "failed")):
        record = path / "gpu-jobs/shared/record.json"
        record.parent.mkdir(parents=True)
        record.write_text(json.dumps({"job_id": "shared", "experiment": 2, "state": state}))
    host = paths[1] / "agents/old-worker/host"
    host.mkdir(parents=True)
    (host / "role.json").write_text('{"role": "worker"}')
    (host / "request.jsonl").write_text('{"number": 2}\n')
    run = registry.scan()[0]
    sibling = registry.get("demo-100002", segment=True)
    append_dashboard_event(
        sibling,
        {
            "phase": "reviewed",
            "latest": attempt(8, 99.0),
            "timestamp": "2026-11-05T01:01:00Z",
        },
    )
    for kind, minute in (("start", 2), ("end", 3)):
        append_dashboard_event(
            sibling,
            {
                "type": f"scoring_{kind}",
                "experiment": 2,
                "timestamp": f"2026-11-05T01:0{minute}:00Z",
            },
        )
    assert views.summary(run, Profiles())["result"]["best"]["n"] == 2
    timeline = views.timeline(run, Profiles())
    assert next(e for e in timeline["experiments"] if e["n"] == 2)["score_at"] == views.timestamp(
        "2026-11-05T00:02:00Z"
    )
    assert timeline["gpu_jobs"][0]["state"] == "succeeded"
    assert not any(i["id"].endswith("old-worker") for i in timeline["instances"])
    assert any(
        i["id"].endswith("old-worker") for i in views.instances_view(run, Profiles())["instances"]
    )
    assert run.events.page(hide={"model_request"})["kinds"]["gpu_job_failed"] == 1
    assert views.summary(sibling, Profiles())["result"]["best"]["n"] == 8


def test_baseline_delivery_repair_does_not_consume_an_experiment_slot(registry):
    run = registry.scan()[0]
    state_path = run.path / "state.json"
    state = json.loads(state_path.read_text())
    repair = attempt(0, 99.0)
    state["history"].append(repair)
    state.update(selection=repair, latest=repair, delivered=True)
    state_path.write_text(json.dumps(state))
    append_dashboard_event(run, {"type": "worker_start", "experiment": 0, "latest": repair})
    host = run.role_root / "worker_reviewer0-worker/host"
    host.mkdir(parents=True)
    (host / "role.json").write_text('{"role": "worker"}')
    (host / "request.jsonl").write_text('{"number": 0}\n')
    summary = views.summary(run, Profiles())
    assert summary["budget"]["experiments"]["submitted"] == 3
    assert summary["result"]["best"]["n"] == 2
    assert (summary["result"]["selected"], summary["result"]["delivered"]) == (0, True)
    assert [e["n"] for e in views.timeline(run, Profiles())["experiments"]] == [1, 2, 3]
    assert views.card(run, Profiles())["done"] == 2
    assert views.card(run, Profiles())["best_n"] == 2
    assert views.instances_view(run, Profiles())["instances"][0]["experiment"] == 0


def test_planner_consultation_does_not_put_worker_in_review(tmp_path):
    run = live_dashboard_run(tmp_path, 3, 40)
    for identifier, role, request in (
        ("worker_reviewer3-worker", "worker", {"number": 3, "instruction": "Shared instruction"}),
        (
            "planner_question",
            "planner",
            {"mode": "answer_question", "experiment": 3, "instruction": "Shared instruction"},
        ),
    ):
        host = run.role_root / identifier / "host"
        host.mkdir(parents=True, exist_ok=True)
        (host / "role.json").write_text(json.dumps({"role": role}))
        file = host / "request.jsonl"
        file.write_text(json.dumps(request) + "\n")
        os.utime(file, (200, 200) if role == "planner" else (100, 100))
    shutil.rmtree(run.role_root / "worker_reviewer3-reviewer")
    row = next(e for e in views.summary(run, Profiles())["experiments"] if e["n"] == 3)
    assert (row["stage_code"], row["stage"]) == ("implementing", "worker")


def test_above_baseline_uses_evaluator_score_not_raw_display_metric(tmp_path):
    path = write_run(tmp_path)
    baseline_path = path / "work/baseline-evaluation.json"
    baseline_path.write_text(
        json.dumps({"valid": True, "score": -10.0, "metrics": {"error": 10.0}})
    )
    state = json.loads((path / "state.json").read_text())
    state["history"][0]["evaluation"].update(score=-9.999, metrics={"error": 9.999})
    # The raw metric improved but the evaluator's gate tied this result to the baseline.
    state["history"][1]["evaluation"].update(score=-10.0, metrics={"error": 9.0})
    (path / "state.json").write_text(json.dumps(state))
    (path / "dashboard.json").write_text('{"score": {"path": "metrics.error"}}')
    summary = views.summary(Registry([tmp_path], []).scan()[0], Profiles())
    card = next(a for a in summary["attention"] if a["code"] == "above_baseline")
    assert (card["value"], card["of"]) == (1, 2)
    assert [e["baseline_relation"] for e in summary["experiments"]] == [1, 0, None]


@pytest.mark.parametrize("study_score", [None, 40])
def test_study_finding_and_scored_candidate_have_distinct_dashboard_states(tmp_path, study_score):
    path = write_run(tmp_path, status="running")
    state_path = path / "state.json"
    state = json.loads(state_path.read_text())
    scored, study = state["history"]
    scored.update(kind="candidate", status="scored", reported_metrics={"by_dataset.a": 1.25})
    scored.pop("accepted")
    scored.pop("review")
    study.update(
        kind="study", status="accepted", question="Does the control work?",
        conclusion="inconclusive", statement="The samples disagree.",
    )
    study.pop("accepted")
    study.pop("evaluation")
    if study_score is not None:
        study["evaluation"] = {"valid": True, "score": study_score}
        study["reported_metrics"] = {"control_gain": 1}
    state["history"].append({
        "number": 3, "kind": "candidate", "status": "under_review",
        "candidate": "work/worker_reviewer3/output",
        "evaluation": {"valid": True, "score": 15},
    })
    state_path.write_text(json.dumps(state))
    run = Registry([tmp_path], []).scan()[0]
    profiles = Profiles()
    summary = views.summary(run, profiles)
    rows = summary["experiments"]
    assert summary["result"]["best"] == {"n": 3, "score": 15, "gain": 5}
    assert views.card(run, profiles)["best"] == 15
    assert rows[1]["score"] is None and rows[1]["baseline_relation"] is None
    assert [(row["kind"], row["state"], row["review_status"]) for row in rows] == [
        ("candidate", "done", "scored"),
        ("study", "done", "accepted"),
        ("candidate", "active", "under_review"),
    ]
    candidate = views.experiment_detail(run, profiles, 1)
    assert candidate["reported_metrics"] == {"by_dataset.a": 1.25}
    finding = views.experiment_detail(run, profiles, 2)
    assert finding["study_question"] == "Does the control work?"
    assert finding["conclusion"] == "inconclusive"
    assert finding["statement"] == "The samples disagree."
    assert finding["evaluation"]["score"] == study_score
    assert finding["reported_metrics"] == ({"control_gain": 1} if study_score else {})
    timeline = views.timeline(run, profiles)
    assert timeline["experiments"][1]["kind"] == "study"
    assert timeline["experiments"][1]["score"] is None
    scored_members = timeline["experiments"][0]["members"]
    assert all(not i["active"] for i in timeline["instances"] if i["id"] in scored_members)


@pytest.fixture
def registry(tmp_path):
    write_run(tmp_path)
    return Registry([tmp_path], [])


@pytest.mark.parametrize("wrapped", [False, True])
def test_dashboard_uses_the_runtime_recorded_by_the_cli(tmp_path, wrapped):
    path = write_run(tmp_path, "demo", wrapped=wrapped)
    runtime_path = path / "runtime-config.json"
    runtime = json.loads(runtime_path.read_text()) | {"planner_mode": "rolling"}
    runtime_path.write_text(json.dumps(runtime))
    if wrapped:
        (path.parent / "runtime.json").write_text(json.dumps({"candidates": 1}))

    run = Registry([tmp_path], []).scan()[0]
    profiles = Profiles()
    card = views.card(run, profiles)
    assert (card["limit"], card["calls_limit"]) == (5, 100)
    summary = views.summary(run, profiles)
    assert summary["budget"]["experiments"]["limit"] == 5
    assert summary["clock"]["limit_s"] == 3600
    config = views.config_view(run, profiles)
    assert config["roles"]["worker"]["model"] == "test-model"
    assert config["roles"]["worker"]["thinking"] == "high"
    assert config["limits"]["model_calls"] == 100
    assert config["limits"]["seconds"] == 3600
    assert config["limits"]["planner_mode"] == "rolling"


def test_effective_time_budget_reaches_summary_and_config(tmp_path):
    path = write_run(tmp_path)
    state = json.loads((path / "state.json").read_text())
    state.update(effective_seconds=5400, original_seconds=3600,
                 time_extensions=[{"seconds": 1800, "timestamp": "2026-11-15T00:00:00+00:00"}])
    (path / "state.json").write_text(json.dumps(state))
    run = Registry([tmp_path], []).scan()[0]
    assert views.summary(run, Profiles())["clock"]["limit_s"] == 5400
    assert views.config_view(run, Profiles())["limits"]["seconds"] == 5400


def test_summary_counts_calls_from_events_not_trajectories(registry):
    summary = views.summary(registry.get("demo-123456"), Profiles())
    share = next(a for a in summary["attention"] if a["code"] == "call_share")
    assert (share["n"], share["value"], share["of"]) == (3, 100, 120)
    assert summary["cost"] == {"usd": pytest.approx(1.2), "requests": 120}


def test_ended_run_has_no_active_experiment(registry):
    summary = views.summary(registry.get("demo-123456"), Profiles())
    states = {row["n"]: row["state"] for row in summary["experiments"]}
    assert states == {1: "done", 2: "done", 3: "unfinished"}
    assert summary["budget"]["experiments"]["active"] == 0
    assert summary["health"]["state"] == "interrupted"
    assert summary["health"]["text"] == "stopped"


def test_card_agrees_with_summary(registry):
    run = registry.get("demo-123456")
    profiles = Profiles()
    card = views.card(run, profiles)
    summary = views.summary(run, profiles)
    assert card["done"] == summary["budget"]["experiments"]["done"] == 2
    assert card["best"] == summary["result"]["best"]["score"] == 13.0
    assert card["gain"] == pytest.approx(summary["result"]["best"]["gain"])
    assert card["active"] == 0
    assert card["health"]["state"] == summary["health"]["state"]


def test_job_comes_from_any_task_name(registry):
    assert registry.get("demo-123456").job == "123456"


def test_old_journal_runs_are_not_listed(tmp_path):
    (tmp_path / "t1-1").mkdir()
    (tmp_path / "t1-1/journal").mkdir()
    assert Registry([tmp_path], []).scan() == []


def test_default_view_has_no_task_content(registry):
    summary = views.summary(registry.get("demo-123456"), Profiles())
    assert summary["result"]["target"] is None
    assert summary["profile"]["columns"] == []
    assert summary["experiments"][0]["extra"] == []


def test_profile_applies_only_to_matching_tasks(tmp_path):
    write_run(tmp_path, "other-1")
    write_run(tmp_path, "vec-2", task="vec_t2_research")
    file = tmp_path / "vec.json"
    file.write_text(
        json.dumps(
            {
                "tasks": ["vec_t*"],
                "target": {"score": 80},
                "columns": [
                    {
                        "label": "Contribution",
                        "path": "review.contribution",
                        "map": {"supported": "supported"},
                    }
                ],
                "notes": [{"tasks": ["vec_t3*"], "where": "experiments", "text": "T3"}],
            }
        )
    )
    registry, profiles = Registry([tmp_path], []), Profiles([file])
    vec = views.summary(registry.get("vec-2"), profiles)
    assert vec["result"]["target"] == {"score": 80}
    assert vec["experiments"][0]["extra"] == ["supported"]
    assert vec["profile"]["notes"] == []
    assert views.summary(registry.get("other-1"), profiles)["result"]["target"] is None


def test_generic_code_has_no_task_content():
    pattern = re.compile(r"\bVEC\b|\bT[123]\b|[Cc]hallenge|baseline-package|synthetic")
    files = [p for p in PACKAGE.rglob("*") if p.suffix in {".py", ".js", ".css", ".html"}]
    assert files
    assert [str(p) for p in files if pattern.search(p.read_text())] == []


def test_page_inlines_every_listed_file():
    html = page.render_page()
    assert "/*CSS*/" not in html and "/*JS*/" not in html
    for name in [*page.CSS, *page.JS]:
        assert (page.WEB / name).read_text().strip()[:60] in html
    listed = {str(p.relative_to(page.WEB)) for p in page.WEB.rglob("*.js")}
    assert listed == {name for name in page.JS if name.endswith(".js")}


def test_page_script_parses(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to parse the page script")
    html = page.render_page()
    script = tmp_path / "page.js"
    script.write_text(html[html.index('"use strict";') : html.rindex("</script>")])
    subprocess.run([node, "--check", str(script)], check=True, capture_output=True)


def test_dashboard_live_refresh_in_node():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to test the page script")
    script = Path(__file__).with_name("dashboard_web") / "live-refresh.cjs"
    subprocess.run([node, "--test", str(script)], check=True)


def test_snapshot_is_one_file_without_host_paths(tmp_path):
    runs = tmp_path / "runs"
    write_run(runs)
    target = write_snapshot(tmp_path / "out", Registry([runs], []).scan(), Profiles())
    text = target.read_text()
    assert 'id="snapshot"' in text
    assert str(tmp_path) not in text
    assert scrub({"a": ["see /home/me/work/x/file.txt now"]}) == {"a": ["see …/file.txt now"]}


def test_snapshot_cli_accepts_a_continuation_or_inner_run(tmp_path, monkeypatch):
    root = write_run(tmp_path, "first", wrapped=True)
    child = write_run(tmp_path, "second", wrapped=True)
    state = json.loads((child / "state.json").read_text())
    state["continuation"] = {"source": str(root)}
    (child / "state.json").write_text(json.dumps(state))
    out = tmp_path / "snapshot"
    monkeypatch.setattr(sys, "argv", ["dashboard", "--snapshot", str(out), str(child)])
    assert dashboard_main() == 0
    assert '"first"' in (out / "index.html").read_text()

    missing = tmp_path / "missing"
    monkeypatch.setattr(sys, "argv", ["dashboard", "--snapshot", str(out), str(missing)])
    with pytest.raises(SystemExit, match="2"):
        dashboard_main()


def test_live_reports_duplicate_names_only_for_affected_runs(server, tmp_path):
    base, runs = server
    duplicate_root = tmp_path / "archive"
    write_run(duplicate_root, "done-1")
    registry = Handler.registry
    assert registry.get("done-1") is not None
    registry.runs_dirs.append(duplicate_root)
    registry.scanned = 0

    status, _, body = fetch(base + "/api/runs")
    assert status == 200, body
    cards = json.loads(body)
    assert [r["name"] for r in cards if "error" not in r] == ["live-2"]
    assert {r["path"] for r in cards if "error" in r} == {
        str(runs / "done-1"),
        str(duplicate_root / "done-1"),
    }
    url = base + "/api/run/summary?run="
    assert fetch(url + "live-2")[0] == 200
    status, _, body = fetch(url + "done-1")
    assert status == 400
    assert str(runs / "done-1") in json.loads(body)["error"]
    assert str(duplicate_root / "done-1") in json.loads(body)["error"]


def test_snapshot_cli_ignores_unselected_duplicate(tmp_path, monkeypatch):
    first = write_run(tmp_path / "a", "same")
    second = write_run(tmp_path / "b", "same")
    state = second / "state.json"
    saved = json.loads(state.read_text())
    saved["history"][1]["evaluation"]["score"] = 42.0
    state.write_text(json.dumps(saved))
    out = tmp_path / "snapshot"
    args = ["dashboard", "--snapshot", str(out), "--runs-dir", str(first.parent), str(second)]
    monkeypatch.setattr(sys, "argv", args)
    assert dashboard_main() == 0
    assert '"best": 42.0' in (out / "index.html").read_text()


def test_snapshot_cli_reports_every_missing_explicit_path(tmp_path, monkeypatch, capsys):
    run = write_run(tmp_path, "valid")
    out = tmp_path / "snapshot"
    missing = [str(tmp_path / name) for name in ("typo", "also-missing")]
    monkeypatch.setattr(sys, "argv", ["dashboard", "--snapshot", str(out), str(run), *missing])
    with pytest.raises(SystemExit, match="2"):
        dashboard_main()
    error = capsys.readouterr().err
    assert all(path in error for path in missing)
    assert not out.exists()


def test_finished_wrapper_runtime_is_still_read(tmp_path, monkeypatch):
    path = write_run(tmp_path, wrapped=True)
    runtime = path / "runtime-config.json"
    config = json.loads(runtime.read_text())
    config["snapshot"] = "model-index.json"
    config["roles"]["worker"]["models"] = "worker-index.json"
    (path.parent / "runtime.json").write_text(json.dumps(config))
    runtime.unlink()

    def catalog(directory, name, window):
        (directory / name).write_text(json.dumps({"providers": {"test-provider": {
            "models": [{"id": "test-model", "contextWindow": window}]
        }}}))

    catalog(path.parent, "model-index.json", 32768)
    catalog(path.parent, "worker-index.json", 65536)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    catalog(elsewhere, "model-index.json", 4096)
    monkeypatch.chdir(elsewhere)
    run = Registry([tmp_path], []).scan()[0]
    assert views.card(run, Profiles())["limit"] == 5
    roles = views.config_view(run, Profiles())["roles"]
    assert roles["worker"]["model"] == "test-model"
    assert roles["planner"]["context_window"] == 32768
    assert roles["worker"]["context_window"] == 65536


def put_native_session(path, instance, role=None):
    host = path / "agents" / instance / "host"
    host.mkdir(parents=True)
    role = role or instance
    (host / "role.json").write_text(json.dumps({"role": role}))
    (host / "request.jsonl").write_text('{"number": 1}\n')
    directory = path / "sessions" / instance
    directory.mkdir(parents=True)
    session = directory / "native.jsonl"
    session.write_text(
        json.dumps({"type": "session", "id": role}) + "\n"
        '{"type":"message","message":{"role":"user","content":"synthetic"}}\n'
    )
    return session


def test_copied_run_uses_local_planner_and_finish_review_sessions(tmp_path):
    source = write_run(tmp_path / "active", "trial")
    for role in ("planner", "finish_reviewer"):
        session = put_native_session(source, role)
        home = source / "agents" / role / "pi-home"
        home.mkdir()
        (home / "sessions").symlink_to(session.parent)
    archived = tmp_path / "archive" / "trial"
    shutil.copytree(source, archived, symlinks=True)
    shutil.rmtree(source)
    run = Registry([], [archived]).scan()[0]
    for role in ("planner", "finish_reviewer"):
        assert run.session_files(role) == [archived / "sessions" / role / "native.jsonl"]
        assert views.session_view(run, role, None, 0)["entries"][-1]["text"] == "synthetic"


def test_planner_wait_reply_and_experiment_kinds_reach_the_page(tmp_path):
    path = write_run(tmp_path)
    state = json.loads((path / "state.json").read_text())
    state["history"][1]["kind"] = "study"
    (path / "state.json").write_text(json.dumps(state))
    session = put_native_session(path, "planner")

    def reply(stamp, text):
        message = {"role": "assistant", "stopReason": "stop", "content": [
            {"type": "text", "text": text}]}
        return json.dumps({"type": "message", "timestamp": stamp, "message": message}) + "\n"

    def ask(stamp):
        message = {"role": "user", "content": "Study 2 finished."}
        return json.dumps({"type": "message", "timestamp": stamp, "message": message}) + "\n"

    with session.open("a") as stream:
        stream.write(ask("2026-11-05T00:01:00+00:00"))
        stream.write(reply("2026-11-05T00:01:05+00:00", "Waiting for\nStudy 2. "))
        stream.write(ask("2026-11-05T00:02:00+00:00"))
        stream.write(reply("2026-11-05T00:02:05+00:00", "Done."))
    run = Registry([tmp_path], []).scan()[0]
    append_dashboard_event(run, {
        "type": "planning_end", "experiments": [], "wait": True,
        "text": "Waiting for\nStudy 2.", "timestamp": "2026-11-05T00:01:06+00:00",
    })
    replies = [
        e for e in views.session_view(run, "planner", None, 0)["entries"]
        if e["k"] == "assistant"
    ]
    assert [e.get("wait") for e in replies] == [True, None]
    planner = next(i for i in views.timeline(run, Profiles())["instances"] if i["id"] == "planner")
    assert planner["waits"] == {"0": "Waiting for\nStudy 2."}
    assert views.usage_view(run)["kinds"] == {"1": "candidate", "2": "study", "3": "candidate"}


def test_session_opens_below_a_search_only_ancestor(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root can list search-only directories")
    parent = tmp_path / "search-only"
    root = write_run(parent)
    role = "worker_reviewer1-worker"
    session = put_native_session(root, role, "worker")
    parent.chmod(0o111)
    try:
        assert session.read_bytes()
        run = Registry([], [root]).scan()[0]
        assert views.session_view(run, role, None, 0)["entries"][-1]["text"] == "synthetic"
        assert views.summary(run, Profiles())["result"]["best"]["score"] == 13.0
    finally:
        parent.chmod(0o700)


def test_summary_accepts_request_log_with_partial_utf8_tail(tmp_path):
    root = write_run(tmp_path)
    put_native_session(root, "planner")
    request = root / "agents/planner/host/request.jsonl"
    with request.open("ab") as stream:
        stream.write(b'{"instruction":"\xe6')
    run = Registry([], [root]).scan()[0]
    assert views.summary(run, Profiles())["result"]["best"]["score"] == 13.0
    assert run.facts()["roles"][0]["request"]["number"] == 1


@pytest.fixture
def server(tmp_path):
    runs = tmp_path / "runs"
    write_run(runs, "done-1")
    write_run(runs, "live-2", status="running")
    Handler.registry, Handler.profiles = Registry([runs], []), Profiles()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", runs
    httpd.shutdown()
    httpd.server_close()


def fetch(url, etag=None):
    request = Request(url, headers={"If-None-Match": etag} if etag else {})
    try:
        with urlopen(request) as response:
            return response.status, response.headers.get("ETag"), response.read()
    except HTTPError as error:
        return error.code, None, error.read()


def test_live_cli_binds_loopback_without_login(tmp_path, monkeypatch, capsys):
    write_run(tmp_path)

    class Server:
        server_port = 8741

        def __init__(self, address, handler):
            assert address == ("127.0.0.1", 8741)
            assert not hasattr(handler, "authorization")

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def serve_forever(self):
            raise KeyboardInterrupt

    monkeypatch.setattr("researchrelay.dashboard.__main__.ThreadingHTTPServer", Server)
    monkeypatch.setattr(sys, "argv", ["dashboard", "--runs-dir", str(tmp_path)])
    assert dashboard_main() == 0
    assert capsys.readouterr().out.splitlines() == [
        "Dashboard: http://127.0.0.1:8741/",
        "",
        "Stopped; runs are unaffected.",
    ]


def test_session_reads_only_resolved_files_inside_the_run(server, tmp_path):
    base, runs = server
    root = runs / "done-1"
    instance = "worker_reviewer1-worker"
    host = root / "agents" / instance / "host"
    host.mkdir(parents=True)
    (host / "role.json").write_text('{"role":"worker"}')
    (host / "request.jsonl").write_text('{"number":1}\n')
    directory = root / "sessions" / instance
    directory.mkdir(parents=True)
    private = tmp_path / "unrelated.jsonl"
    private.write_text('{"type":"message","message":{"role":"user","content":"unrelated"}}\n')
    (directory / "linked.jsonl").symlink_to(private)
    url = f"{base}/api/session?run=done-1&inst={instance}"
    status, _, body = fetch(url)
    assert status == 200 and json.loads(body)["files"] == []

    local = root / "saved-session.jsonl"
    local.write_text('{"type":"message","message":{"role":"user","content":"allowed"}}\n')
    (directory / "worker.jsonl").symlink_to(local)
    status, _, body = fetch(url)
    assert status == 200
    assert [item["text"] for item in json.loads(body)["entries"]] == ["allowed"]


def test_summary_answers_304_until_the_run_changes(server):
    base, runs = server
    url = f"{base}/api/run/summary?run=done-1"
    status, etag, body = fetch(url)
    assert status == 200 and json.loads(body)["name"] == "done-1"
    assert fetch(url, etag)[0] == 304
    with (runs / "done-1/events.jsonl").open("a") as stream:
        stream.write("{}\n")
    assert fetch(url, etag)[0] == 200


def test_summary_etag_tracks_run_completion_with_recently_cached_facts(server, monkeypatch):
    monkeypatch.setattr("researchrelay.dashboard.registry.time.time", lambda: 100.0)
    base, runs = server
    url = f"{base}/api/run/summary?run=live-2"
    status, live_tag, body = fetch(url)
    assert status == 200 and live_tag and not json.loads(body)["ended"]

    run = runs / "live-2"
    state = json.loads((run / "state.json").read_text())
    state.update(status="completed", goal_met=True)
    (run / "state.json").write_text(json.dumps(state))
    (run / "result.json").write_text("{}")

    status, final_tag, body = fetch(url, live_tag)
    assert status == 200 and final_tag and final_tag != live_tag
    assert json.loads(body)["ended"]
    assert fetch(url, final_tag)[0] == 304


def test_quiet_live_run_still_gets_fresh_answers(server, monkeypatch):
    # With no new writes a stuck run keeps its rev, so its tag must still move with time.
    _, runs = server
    run = Handler.registry.get("live-2")
    before = run.etag()
    now = __import__("time").time()
    monkeypatch.setattr("researchrelay.dashboard.registry.time.time", lambda: now + 60)
    assert run.etag() != before and run.etag().startswith(run.rev())
    assert (runs / "live-2/result.json").exists() is False


@pytest.mark.parametrize("shared", [False, True], ids=["per-role", "shared-finished"])
def test_experiment_sessions_use_per_role_directories(server, shared):
    base, runs = server
    run = runs / "done-1"
    names = {"worker": "worker.jsonl", "reviewer": "2026-11-05T00-00-00-000Z_reviewer.jsonl"}
    for name, filename in names.items():
        folder = f"worker_reviewer1-{name}"
        role = name if name == "worker" else "experiment_reviewer"
        agent = run / "agents" / folder
        (agent / "host").mkdir(parents=True)
        (agent / "host/role.json").write_text(json.dumps({"role": role}))
        (agent / "host/request.jsonl").write_text(json.dumps({"number": 1}) + "\n")
        directory = run / "sessions" / ("worker_reviewer1" if shared else folder)
        directory.mkdir(parents=True, exist_ok=True)
        (agent / "pi-home").mkdir()
        (agent / "pi-home/sessions").symlink_to(directory, target_is_directory=True)
        records = [
            {"type": "session", "id": name},
            {"type": "message", "message": {"role": "user", "content": f"hello {name}"}},
        ]
        (directory / filename).write_text("".join(json.dumps(record) + "\n" for record in records))

    status, _, body = fetch(f"{base}/api/run/instances?run=done-1")
    assert status == 200
    assert {(r["id"], r["role"], r["experiment"]) for r in json.loads(body)["instances"]} == {
        ("worker_reviewer1-reviewer", "experiment_reviewer", 1),
        ("worker_reviewer1-worker", "worker", 1),
    }
    for name, filename in names.items():
        status, _, body = fetch(f"{base}/api/session?run=done-1&inst=worker_reviewer1-{name}")
        assert status == 200
        session = json.loads(body)
        assert session["files"] == [filename]
        assert [e["text"] for e in session["entries"] if e["k"] == "user"] == [f"hello {name}"]


def test_continuation_http_keeps_root_segment_logs_separate(server, continuation_chain):
    base, _ = server
    registry, _ = continuation_chain
    Handler.registry = registry
    cards = json.loads(fetch(f"{base}/api/runs")[2])
    assert [card["name"] for card in cards] == ["demo-100001"]
    summary = json.loads(fetch(f"{base}/api/run/summary?run=demo-100001")[2])
    raw = json.loads(fetch(f"{base}/api/run/summary?run=demo-100001&segment=1")[2])
    assert len(summary["segments"]) == 4 and raw["segments"] == []
    assert summary["job"]["id"] == "100004" and raw["job"]["id"] == "100001"
    logical_events = json.loads(fetch(f"{base}/api/events?run=demo-100001")[2])
    raw_events = json.loads(fetch(f"{base}/api/events?run=demo-100001&segment=1")[2])
    assert logical_events["kinds"]["model_request"] == 720
    assert raw_events["kinds"]["model_request"] == 240


def test_listing_and_unknown_requests(server):
    base, _ = server
    names = {card["name"] for card in json.loads(fetch(f"{base}/api/runs")[2])}
    assert names == {"done-1", "live-2"}
    assert fetch(f"{base}/api/run/summary?run=nope")[0] == 404
    assert fetch(f"{base}/api/run/experiment?run=done-1&n=99")[0] == 404
    assert fetch(f"{base}/api/session?run=done-1&inst=../x")[0] == 404


def test_server_never_writes_into_a_run(server):
    base, runs = server
    before = sorted(str(p) for p in runs.rglob("*"))
    times = {p: os.stat(p).st_mtime_ns for p in runs.rglob("*") if p.is_file()}
    for path in ("summary", "timeline", "config", "instances", "usage"):
        assert fetch(f"{base}/api/run/{path}?run=done-1")[0] == 200
    assert fetch(f"{base}/api/events?run=done-1&hide=model_request")[0] == 200
    assert sorted(str(p) for p in runs.rglob("*")) == before
    assert {p: os.stat(p).st_mtime_ns for p in times} == times


def test_paths_split_into_shared_and_role_specific(tmp_path, monkeypatch):
    write_run(tmp_path)
    run = Registry([tmp_path], []).get("demo-123456")
    assert run is not None
    root = str(run.path.resolve())
    rows = [
        {"id": "planner", "role": "planner", "scope": None, "request_time": 1.0},
        {"id": "worker_1", "role": "worker", "scope": None, "request_time": 2.0},
        {"id": "worker_2", "role": "worker", "scope": None, "request_time": 3.0},
    ]
    mounts = {
        "planner": [("/work/planner", "rw", f"{root}/work/planner")],
        "worker_1": [("/work/w1", "rw", f"{root}/work/w1")],
        "worker_2": [("/work/w2", "rw", f"{root}/work/w2")],
    }

    def paths(_, row, __):
        base = [
            ("/usr", "ro", "/usr"),
            ("/task.md", "ro", f"{root}/agents/{row['id']}/host/prompt.md"),
        ]
        items = [
            {"target": t, "mode": m, "source": s, "kind": "bind"}
            for t, m, s in base + mounts[row["id"]]
        ]
        return {"paths": items, "path_source": "recorded"}

    monkeypatch.setattr(views, "path_profile", paths)
    monkeypatch.setattr(run, "facts", lambda: {"roles": rows, "config": {}})
    value = views.paths_view(run, {})
    assert [p["target"] for p in value["shared"]] == ["/usr"]
    assert [p["target"] for p in value["own"]] == ["/task.md"]
    assert value["own"][0]["source"] == "run/agents/<instance>/host/prompt.md"
    planner, worker = value["roles"]
    assert [p["target"] for p in planner["paths"]] == ["/work/planner"]
    assert worker["instance"] == "worker_2" and worker["instances"] == ["worker_1", "worker_2"]
    assert (
        views.paths_view(run, {"worker": "worker_1"})["roles"][1]["paths"][0]["target"]
        == "/work/w1"
    )


def test_timeline_places_each_score_at_its_scoring_time(registry):
    run = registry.get("demo-123456")
    with (run.path / "events.jsonl").open("a") as stream:
        for phase, stamp in (("start", "01:00:00"), ("end", "02:00:00")):
            event = {
                "type": f"scoring_{phase}",
                "phase": f"scoring_{phase}",
                "experiment": 2,
                "timestamp": f"2026-11-05T{stamp}+00:00",
            }
            stream.write(json.dumps(event) + "\n")
    rows = {e["n"]: e for e in views.timeline(run, Profiles())["experiments"]}
    assert rows[2]["score_at"] == views.timestamp("2026-11-05T02:00:00+00:00")
    assert rows[1]["score_at"] is None


def gpu_events(path: Path, job: str, experiment: int, *steps, **end):
    """Append one job's events; each step is (state, HH:MM:SS) and `end` goes on the last."""
    with (path / "events.jsonl").open("a") as stream:
        for index, (state, stamp) in enumerate(steps):
            event = {
                "type": f"gpu_job_{state}",
                "phase": f"gpu_job_{state}",
                "experiment": experiment,
                "job_id": job,
                "timestamp": f"2026-11-05T{stamp}+00:00",
                **(end if index == len(steps) - 1 else {}),
            }
            stream.write(json.dumps(event) + "\n")


def three_gpu_jobs(path: Path):
    gpu_events(
        path,
        "aaaa",
        1,
        ("queued", "01:00:00"),
        ("submitted", "01:00:01"),
        ("running", "01:00:30"),
        ("failed", "01:00:40"),
        exit_code=1,
        message="FAILED",
    )
    gpu_events(
        path,
        "bbbb",
        1,
        ("queued", "01:01:00"),
        ("running", "01:02:00"),
        ("succeeded", "01:03:00"),
        exit_code=0,
    )
    gpu_events(path, "cccc", 2, ("queued", "01:00:00"), ("cancelled", "01:00:20"))


def test_run_without_gpu_jobs_has_no_gpu_figures(registry):
    run = registry.get("demo-123456")
    summary = views.summary(run, Profiles())
    assert summary["gpu"] is None
    assert [row["gpu"] for row in summary["experiments"]] == [None, None, None]
    assert views.timeline(run, Profiles())["gpu_jobs"] == []
    assert views.experiment_detail(run, Profiles(), 1)["gpu_jobs"] == []


def test_gpu_jobs_are_counted_per_run_and_per_experiment(registry):
    run = registry.get("demo-123456")
    three_gpu_jobs(run.path)
    summary = views.summary(run, Profiles())
    assert summary["gpu"] == {
        "jobs": 3,
        "gpu_s": 70.0,
        "queued_s": 110.0,
        "failed": 1,
        "cancelled": 1,
        "running": 0,
        "queued": 0,
    }
    per_experiment = {row["n"]: row["gpu"] for row in summary["experiments"]}
    assert (per_experiment[1]["jobs"], per_experiment[1]["gpu_s"]) == (2, 70.0)
    assert (per_experiment[2]["jobs"], per_experiment[2]["cancelled"]) == (1, 1)
    assert per_experiment[3] is None
    jobs = views.experiment_detail(run, Profiles(), 1)["gpu_jobs"]
    assert [(j["id"], j["state"], j["queued_s"], j["run_s"], j["exit_code"]) for j in jobs] == [
        ("aaaa", "failed", 30.0, 10.0, 1),
        ("bbbb", "succeeded", 60.0, 60.0, 0),
    ]
    never_ran = views.experiment_detail(run, Profiles(), 2)["gpu_jobs"][0]
    assert (never_ran["state"], never_ran["queued_s"], never_ran["run_s"]) == (
        "cancelled",
        20.0,
        None,
    )
    assert [j["id"] for j in views.timeline(run, Profiles())["gpu_jobs"]] == [
        "aaaa",
        "cccc",
        "bbbb",
    ]


def test_gpu_record_gives_scheduler_times_and_request(registry):
    run = registry.get("demo-123456")
    three_gpu_jobs(run.path)
    start = views.timestamp("2026-11-05T01:00:00+00:00")
    assert start is not None
    record = run.path / "gpu-jobs/aaaa/record.json"
    record.parent.mkdir(parents=True)
    record.write_text(
        json.dumps(
            {
                "job_id": "aaaa",
                "experiment": 1,
                "state": "failed",
                "gpus": 2,
                "minutes": 5,
                "submitted": start,
                "started": start + 20,
                "ended": start + 24,
                "exit_code": 1,
                "message": "FAILED",
                "script_sha256": "legacy digest",
                "file_manifest": [{"path": "predict.py", "size": 7, "sha256": "legacy digest"}],
                "stdout": str(run.path / "work/worker_reviewer1/gpu-jobs/aaaa/stdout.log"),
            }
        )
    )
    job = views.experiment_detail(run, Profiles(), 1)["gpu_jobs"][0]
    assert (job["queued_s"], job["run_s"], job["gpus"], job["minutes"]) == (20.0, 4.0, 2, 5)
    assert not {"stdout", "script_sha256", "file_manifest"} & job.keys()
    # Two GPUs for four seconds are eight GPU-seconds; the other job ran for sixty.
    assert views.summary(run, Profiles())["gpu"]["gpu_s"] == 68.0


def test_active_gpu_jobs_are_measured_up_to_now():
    events = [
        {"type": "gpu_job_queued", "job_id": "q", "experiment": 1},
        {"type": "gpu_job_queued", "job_id": "r", "experiment": 1},
        {"type": "gpu_job_running", "job_id": "r", "experiment": 1},
    ]
    stamps = ("2026-11-05T01:00:00+00:00", "2026-11-05T01:00:10+00:00", "2026-11-05T01:00:40+00:00")
    trail = [{**event, "timestamp": stamp} for event, stamp in zip(events, stamps, strict=True)]
    now = views.timestamp("2026-11-05T01:02:00+00:00")
    assert now is not None
    waiting, running = gpu.view(gpu.collect([], trail), now)
    assert (waiting["state"], waiting["queued_s"], waiting["run_s"]) == ("queued", 120.0, None)
    assert (running["state"], running["queued_s"], running["run_s"]) == ("running", 30.0, 80.0)
    totals = gpu.totals([waiting, running])
    assert totals is not None
    assert (totals["running"], totals["queued"], totals["failed"]) == (1, 1, 0)


@pytest.mark.parametrize("with_record", [False, True])
def test_interrupted_gpu_duration_stops_at_last_observation(registry, monkeypatch, with_record):
    run = registry.scan()[0]
    gpu_events(
        run.path,
        "r",
        1,
        ("queued", "01:00:00"),
        ("running", "01:00:10"),
        ("running", "01:00:25"),
        ("cancel_failed", "01:01:00"),
        message="not confirmed",
    )
    if with_record:
        record = run.path / "gpu-jobs/r/record.json"
        record.parent.mkdir(parents=True)
        record.write_text(
            json.dumps(
                {
                    "job_id": "r",
                    "experiment": 1,
                    "state": "running",
                    "gpus": 1,
                    "submitted": views.timestamp("2026-11-05T01:00:00Z"),
                    "started": views.timestamp("2026-11-05T01:00:10Z"),
                    "cancel_error": "not confirmed",
                }
            )
        )
    for day in (6, 7):
        now = views.timestamp(f"2026-11-0{day}T00:00:00Z")
        monkeypatch.setattr(views.time, "time", lambda: now)
        job = views.timeline(run, Profiles())["gpu_jobs"][0]
        assert (job["state"], job["run_s"], job["ended"]) == ("unknown", 15, None)
        assert job["partial_until"] == views.timestamp("2026-11-05T01:00:25Z")
        assert job["message"] == "not confirmed"
        assert views.experiment_detail(run, Profiles(), 1)["gpu_jobs"][0] == job
        assert views.summary(run, Profiles())["gpu"]["gpu_s"] == 15


def test_dashboard_tracks_unknown_gpu_submission_until_reconciled():
    trail = [
        {"type": f"gpu_job_{state}", "job_id": identifier, "experiment": 1}
        for identifier, state in (("a", "unknown"), ("b", "unknown"), ("b", "queued"))
    ]
    rows = gpu.collect([], trail)
    assert [(job["state"], job["ended"]) for job in rows] == [("unknown", None), ("queued", None)]
    totals = gpu.totals(gpu.view(rows, 0))
    assert totals is not None and totals["queued"] == 2 and totals["failed"] == 0


def test_snapshot_keeps_gpu_jobs_without_host_paths(tmp_path):
    runs = tmp_path / "runs"
    path = write_run(runs)
    gpu_events(
        path,
        "aaaa",
        1,
        ("queued", "01:00:00"),
        ("failed", "01:00:40"),
        message=f"sbatch: cannot open {path}/gpu-jobs/aaaa/job.sh",
    )
    target = write_snapshot(tmp_path / "out", Registry([runs], []).scan(), Profiles())
    text = target.read_text()
    assert '"gpu_jobs"' in text and "sbatch: cannot open" in text
    assert str(tmp_path) not in text


def session_lines(*entries):
    """Native session lines with one-second timestamps."""
    lines = [{"type": "session", "id": "planner", "timestamp": "2026-12-01T00:00:00Z"}]
    for second, entry in enumerate(entries, 1):
        lines.append({"timestamp": f"2026-12-01T00:00:{second:02d}Z", **entry})
    return "".join(json.dumps(line) + "\n" for line in lines)


def user(text):
    return {"type": "message", "message": {"role": "user", "content": text}}


def call(name, stop="toolUse", **arguments):
    content = [{"type": "toolCall", "id": f"c-{name}", "name": name, "arguments": arguments}]
    return {
        "type": "message",
        "message": {"role": "assistant", "stopReason": stop, "content": content},
    }


def result(name, text, error=False):
    message = {"role": "toolResult", "toolCallId": f"c-{name}", "toolName": name}
    return {"type": "message", "message": {**message, "isError": error, "content": text}}


def test_accepted_respond_closes_the_turn(tmp_path):
    from researchrelay.dashboard.model.sessions import SessionFile

    path = tmp_path / "s.jsonl"
    path.write_text(
        session_lines(
            user("Task: plan."),
            call("bash", command="ls"),
            result("bash", "ok"),
            call("respond", response="plan"),
            result("respond", "Invalid arguments", error=True),
            call("respond", response={"stop": False}),
            result("respond", "Accepted."),
            {"type": "custom", "customType": "harness_ready", "data": {}},
            user("Experiment 1 finished."),
            call("respond", response={"stop": True}),
            result("respond", "Accepted."),
            user("Experiment 2 finished."),
            call("bash", command="ls"),
        )
    )
    handle = SessionFile(path)
    handle.update()
    turns = handle.stats["turns"]
    assert [open_ for *_, open_ in turns] == [False, False, True]
    assert [end - start for start, end, _ in turns] == [6, 2, 1]


def test_session_entries_name_host_messages_and_hide_bridge_bookkeeping():
    from researchrelay.dashboard.model.sessions import view_entry

    def view(entry):
        return view_entry(0, {"timestamp": "2026-12-01T00:00:00Z", **entry})

    def visible(entry):
        value = view(entry)
        assert value is not None
        return value

    for ctype in ("harness_ready", "harness_call_request", "harness_tool_request"):
        assert view({"type": "custom", "customType": ctype, "data": {"id": "1"}}) is None
    question = visible(user(
        "The worker on experiment 2 asks:\nWhich seed?\n\nAnswer with respond."
    ))
    reminder = visible(user("Your turn ended without an accepted response. Submit it."))
    old_question = visible(user("Experiment 1's worker has asked one question. Read the log."))
    assert (question["src"], question["hint"]) == ("question", "Which seed?")
    for label in ("Experiment 2", "Study 2"):
        question = visible(user(f"The worker on {label} asks:\nWhich seed?"))
        assert (question["src"], question["hint"]) == ("question", "Which seed?")
    assert (reminder["src"], old_question["src"]) == ("reminder", "question")
    assert visible(user("Experiment 1 finished."))["src"] == "request"
    reply = visible(call("respond", response={"verdict": "revise", "feedback": "x"}))
    assert reply["blocks"][0]["hint"] == "revise"
    assert visible(call("bash", command="ls -la\necho done"))["blocks"][0]["hint"] == "ls -la"
    nested = result("codemode", "Script failed")
    nested["message"]["details"] = {
        "calls": [{"name": "read", "args": '{"path":"a.py","limit":5', "status": "error"}]
    }
    assert visible(nested)["calls"] == [{"name": "read", "hint": "a.py", "err": True}]


GRAPH = {
    "version": 1,
    "baseline_score": -16.5,
    "selected": 2,
    "best": 3,
    "note": "Blends cannot be delivered.",
    "experiments": [
        {
            "number": 1,
            "parent": 0,
            "kind": "study",
            "status": "accepted",
            "conclusion": "supported",
            "family": "kernels",
            "method": "Update the metric once",
            "versus": "control keeps the metric",
        },
        {
            "number": 2,
            "parent": 1,
            "kind": "candidate",
            "status": "accepted",
            "score": -14.8,
            "control": "better",
            "control_gain": 0.06,
            "family": "kernels",
            "method": "Full data",
        },
        {"number": 3, "parent": 2, "kind": "candidate", "score": -14.7, "family": "blends"},
    ],
    "relations": [
        {"from": 1, "to": [2], "type": "study_to_candidate", "note": "rerun on all data"}
    ],
}


def write_graph(run_path: Path, content) -> None:
    folder = run_path.parent / f"{run_path.name}-closeout"
    folder.mkdir()
    text = content if isinstance(content, str) else json.dumps(content)
    (folder / "experiment-graph.json").write_text(text)


def graph_of(tmp_path, name):
    from researchrelay.dashboard.model.graph import graph_view

    return graph_view(Registry([tmp_path], []).get(name))


@pytest.mark.parametrize("wrapped", [False, True])
def test_graph_file_in_the_closeout_directory_is_read(tmp_path, wrapped):
    path = write_run(tmp_path, "done", status="completed", wrapped=wrapped)
    write_graph(path.parent if wrapped else path, GRAPH)
    view = graph_of(tmp_path, "done")
    assert view["ended"] and view["error"] is None and view["warnings"] == []
    graph = view["graph"]
    assert (graph["selected"], graph["best"], graph["baseline_score"]) == (2, 3, -16.5)
    assert [e["parent"] for e in graph["experiments"]] == [0, 1, 2]
    assert graph["experiments"][1]["control"] == "better"
    assert graph["experiments"][2]["status"] is None and graph["experiments"][2]["method"] is None
    assert graph["relations"] == [
        {"from": 1, "to": [2], "type": "study_to_candidate", "note": "rerun on all data"}
    ]
    assert not (path / "experiment-graph.json").exists()
    assert view["times"] is None  # the fixture run has no timed experiment spans


def test_graph_keeps_study_comparison_but_excludes_study_from_best_and_selected():
    from researchrelay.dashboard.model.graph import parse_graph

    study = {**GRAPH["experiments"][0], "score": 40, "control": "better", "control_gain": 1}
    data = {**GRAPH, "best": 1, "selected": 1, "experiments": [study, *GRAPH["experiments"][1:]]}
    graph, warnings = parse_graph(data)
    assert graph["best"] is None and graph["selected"] is None
    assert warnings == ["selected 1 is a study", "best 1 is a study"]
    study = graph["experiments"][0]
    assert (study["kind"], study["score"], study["control"], study["control_gain"]) == (
        "study", 40, "better", 1,
    )


def test_graph_times_come_from_the_run_records(tmp_path):
    path = write_run(tmp_path, "done", status="completed")
    write_graph(path, GRAPH)
    stamp = "2026-11-05T00:{:02d}:00+00:00"
    marks = [
        ("assumption_start", 1, 1),
        ("assumption_end", 1, 10),
        ("assumption_start", 2, 12),
        ("assumption_end", 2, 30),
        ("review_start", 2, 40),
        ("review_end", 2, 44),
        ("assumption_start", 3, 31),
    ]
    with (path / "events.jsonl").open("a") as log:
        for kind, number, minute in marks:
            event = {"type": kind, "experiment": number, "timestamp": stamp.format(minute)}
            log.write(json.dumps(event) + "\n")
    times = graph_of(tmp_path, "done")["times"]
    rows = times["experiments"]
    assert rows["2"]["end"] - rows["2"]["start"] == 18 * 60
    assert [b - a for a, b in rows["2"]["reviews"]] == [4 * 60]
    assert rows["1"]["reviews"] == [] and "3" not in rows  # an unfinished span is not a time
    assert times["start"] <= rows["1"]["start"] and times["end"] >= rows["2"]["reviews"][0][1]


def test_graph_absent_while_running_and_after_the_run(tmp_path):
    write_run(tmp_path, "live", status="running")
    write_run(tmp_path, "done", status="completed")
    assert graph_of(tmp_path, "live") == {
        "ended": False,
        "graph": None,
        "error": None,
        "warnings": [],
        "times": None,
    }
    assert graph_of(tmp_path, "done") == {
        "ended": True,
        "graph": None,
        "error": None,
        "warnings": [],
        "times": None,
    }


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{not json", "is not valid JSON"),
        ({"experiments": "none"}, "needs an experiments list"),
        ({"experiments": [{"number": 1, "parent": 4, "kind": "candidate"}]}, "parent 4 is not in"),
        ({"experiments": [{"number": 1, "parent": 0, "kind": "trial"}]}, "kind candidate or study"),
        (
            {
                "experiments": [
                    {"number": 1, "parent": 2, "kind": "study"},
                    {"number": 2, "parent": 1, "kind": "study"},
                ]
            },
            "loops",
        ),
    ],
)
def test_malformed_graph_file_gives_one_line(tmp_path, content, message):
    path = write_run(tmp_path, "done", status="completed")
    write_graph(path, content)
    view = graph_of(tmp_path, "done")
    assert view["graph"] is None and message in view["error"] and "\n" not in view["error"]


def test_sparse_graph_file_renders_and_bad_optional_fields_become_warnings(tmp_path):
    path = write_run(tmp_path, "done", status="completed")
    write_graph(
        path,
        {
            "experiments": [
                {"number": 1, "parent": 0, "kind": "candidate", "status": "great", "score": "high"},
                {"number": 2, "parent": 1, "kind": "study"},
            ],
            "relations": [{"from": 1, "to": [9], "type": "transfer"}],
            "selected": 7,
        },
    )
    view = graph_of(tmp_path, "done")
    first = view["graph"]["experiments"][0]
    assert first["status"] is None and first["score"] is None
    assert view["graph"]["relations"] == [] and view["graph"]["selected"] is None
    assert len(view["warnings"]) == 4


def test_graph_route_and_snapshot(server, tmp_path):
    base, runs = server
    write_graph(runs / "done-1", GRAPH)
    status, etag, body = fetch(f"{base}/api/run/graph?run=done-1")
    assert status == 200 and etag is None
    assert json.loads(body)["graph"]["selected"] == 2
    page_path = write_snapshot(tmp_path / "snap", Registry([runs], []).scan(), Profiles())
    assert '"relations"' in page_path.read_text()


def test_study_drawer_shows_locked_evidence_and_labels_worker_conclusion(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to test the page script")
    study = {
        "n": 1, "kind": "study", "reported_metrics": {"control_gain": 1},
        "evaluation": {"valid": True, "score": 8, "passed": False,
                       "feedback": "Candidate was valid; goal not met."},
        "conclusion": "inconclusive", "statement": "Awaiting the comparison.", "members": [],
    }
    sources = [
        "js/core/strings.js", "js/core/format.js", "js/core/html.js", "js/views/experiments.js",
    ]
    script = tmp_path / "study.cjs"
    script.write_text(
        "const vm = require('vm'), fs = require('fs');\n"
        "const ctx = vm.createContext({document: {addEventListener() {}}});\n"
        f"for (const f of {json.dumps([str(page.WEB / s) for s in sources])}) "
        "vm.runInContext(fs.readFileSync(f, 'utf8'), ctx);\n"
        f"ctx.study = {json.dumps(study)};\n"
        "console.log(vm.runInContext('String(ExperimentDrawer(study))', ctx));\n"
    )
    html = subprocess.run([node, str(script)], check=True, capture_output=True, text=True).stdout
    assert "Locked study evaluation" in html and "control_gain" in html
    assert "Worker conclusion (written before the locked evaluation): inconclusive" in html
    assert "Awaiting the comparison." in html
    assert "Candidate" not in html and "goal not met" not in html


def test_graph_relation_chips_use_plain_wording(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to test the page script")
    graph = {
        "selected": None,
        "experiments": [
            {"number": 1, "parent": 0, "kind": "study"},
            {"number": 2, "parent": 0, "kind": "candidate"},
            {"number": 3, "parent": 2, "kind": "candidate"},
        ],
        "relations": [
            {"from": 1, "to": [3], "type": "finding"},
            {"from": 2, "to": [3], "type": "finding"},
            {"from": 1, "to": [3], "type": "study_to_candidate"},
            {"from": 1, "to": [3], "type": "member"},
            {"from": 2, "to": [3], "type": "member"},
            {"from": 2, "to": [3], "type": "recipe"},
        ],
    }
    sources = ["js/core/strings.js", "js/core/format.js", "js/core/html.js", "js/views/graph.js"]
    script = tmp_path / "chips.cjs"
    script.write_text(
        "const vm = require('vm'), fs = require('fs');\n"
        "const ctx = vm.createContext({document: {addEventListener() {}}});\n"
        f"for (const f of {json.dumps([str(page.WEB / s) for s in sources])}) "
        "vm.runInContext(fs.readFileSync(f, 'utf8'), ctx);\n"
        f"ctx.g = {json.dumps(graph)};\n"
        "const out = vm.runInContext('egChips(3, egModel(g)).map(String)', ctx);\n"
        "console.log(JSON.stringify(out.map(s => s.replace(/<[^>]+>/g, ''))));\n"
    )
    result = subprocess.run([node, str(script)], check=True, capture_output=True, text=True)
    assert json.loads(result.stdout) == [
        "after study 1",
        "after result 2",
        "full run of study 1",
        "blends 1, 2",
        "same recipe as 2",
    ]
