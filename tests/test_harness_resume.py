"""Closed-run continuation retains artifacts, admission and provider budgets."""

import json
import shutil
import time
from pathlib import Path

import pytest
from test_harness_engine import EXAMPLE, DeliveryEvaluator, FakeEvaluator, ScriptedAgents

from researchrelay.common import RelayError
from researchrelay.harness import cli
from researchrelay.harness.engine import Harness, Limits
from researchrelay.harness.evaluator import _ExecutionFailure
from researchrelay.harness.events import span
from researchrelay.harness.freeze import relocate
from researchrelay.harness.requests import append_request, request_records
from researchrelay.harness.resume import load_resume
from researchrelay.harness.task import Task


def source_run(tmp_path, task=None):
    source = tmp_path / "source"
    task = task or Task.load(EXAMPLE)
    config = {"seconds": 100, "model_calls": 20, "candidates": 2}
    limits = Limits(seconds=100, model_calls=20, candidates=2)
    pair = source / "work/worker_reviewer1"
    (pair / "output").mkdir(parents=True)
    (pair / "output/answer.txt").write_text("42")
    (pair / "worker-response.json").write_text('{"summary":"Already implemented"}')
    request = source / "agents/worker_reviewer1-worker/host/request.jsonl"
    request.parent.mkdir(parents=True)
    request.write_text('{"number":1}\n')
    request.with_name("context.json").write_text('{"number":1,"attempt":0}')
    state = {
        "status": "interrupted",
        "shutdown_confirmed": True,
        "selection": None,
        "delivered": False,
        "model_calls": 3,
        "elapsed_seconds": 5,
        "history": [],
        "baseline": None,
        "admitted": 1,
        "planner_notified": 0,
        "pending_experiments": [
            {"number": 1, "instruction": "Sum", "parent": 0, "execution": "serial"}
        ],
    }
    for name, value in (
        ("result.json", state),
        ("task-view.json", task.public_view()),
        ("evaluation-contract.json", task.evaluation_contract()),
        ("runtime-config.json", config),
    ):
        (source / name).write_text(json.dumps(value))
    return source, task, config, limits


def test_resume_requires_evaluation_contract(tmp_path):
    source, task, config, limits = source_run(tmp_path)
    (source / "evaluation-contract.json").unlink()
    with pytest.raises(RelayError, match="source run has no evaluation-contract.json"):
        load_resume(source, task, config, limits)


@pytest.fixture
def frozen_evaluation(tmp_path):
    package = tmp_path / "package"
    shutil.copytree(EXAMPLE.parent, package / "task")
    (package / "source-commit.txt").write_text("fixture\n")
    (package / "source").mkdir()
    shutil.move(package / "task/evaluator", package / "source/evaluator")
    delivery_input = tmp_path / "external.txt"
    delivery_input.write_text("external data")
    path = package / "task/task.json"
    (path.parent / "evaluator-input.txt").write_text("different data")
    (path.parent / "private/other.txt").write_text("different truth")
    value = json.loads(path.read_text())
    value["evaluator"].update(
        directory=str(package / "source/evaluator"),
        generate=["generate"],
        finalize=["finalize"],
        delivery_inputs={"delivery": str(delivery_input)},
        parameters={"count": 1},
    )
    path.write_text(json.dumps(value))
    source, _, config, limits = source_run(tmp_path, Task.load(path))
    contract = {
        **value["evaluator"],
        "directory": "source/evaluator",
        "inputs": {"numbers": "task/numbers.txt"},
        "private_inputs": {"expected": "task/private/expected.txt"},
    }
    (source / "evaluation-contract.json").write_text(json.dumps(contract))
    return source, path, value, config, limits


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("command", ["different-score"]),
        ("generate", ["different-generate"]),
        ("finalize", ["different-finalize"]),
        ("parameters", {"count": True}),
        ("private_inputs", {"other": "private/expected.txt"}),
        ("private_inputs", {"expected": "private/other.txt"}),
        ("delivery_inputs", {}),
        ("delivery_inputs", {"delivery": "numbers.txt"}),
        ("directory", "."),
        ("inputs", {"numbers": "evaluator-input.txt"}),
    ],
)
def test_resume_rejects_changed_evaluator(frozen_evaluation, field, replacement):
    source, path, value, config, limits = frozen_evaluation
    target = value if field == "inputs" else value["evaluator"]
    target[field] = replacement
    path.write_text(json.dumps(value))
    with pytest.raises(RelayError, match="evaluator differs"):
        load_resume(source, Task.load(path), config, limits)


def test_resume_accepts_rebound_frozen_evaluator(frozen_evaluation):
    source, path, value, config, limits = frozen_evaluation
    package = path.parents[1]
    moved = package.with_name("new-package")
    shutil.copytree(package, moved)
    new_task = moved / "task/task.json"
    new_task.write_text(json.dumps(relocate(value, package, moved)))
    shutil.rmtree(package)
    resume = load_resume(source, Task.load(new_task), config, limits)
    assert resume.saved_workers == {1: {"summary": "Already implemented"}}


@pytest.mark.parametrize("delivery_attempt", [0, 1])
def test_resume_old_delivery_failure_reselects_without_research_or_rescoring(
    tmp_path, delivery_attempt
):
    class OldFatalHarness(Harness):
        def _finish(self):
            assert self.selection is not None
            with span(
                self.directory,
                "delivery",
                experiment=self.selection["number"],
                attempt=delivery_attempt,
            ):
                raise _ExecutionFailure("old candidate delivery failure")

    task = Task.load(EXAMPLE)
    config = {"seconds": 100, "model_calls": 50, "candidates": 2}
    limits = Limits(**config)
    source = tmp_path / "source"
    first = OldFatalHarness(
        task,
        source,
        agents=ScriptedAgents(answers=(40, 41)),
        evaluator=FakeEvaluator(),
        limits=limits,
        deadline=time.monotonic() + 30,
    ).run()
    assert first["status"] == "interrupted" and first["selection"]["number"] == 2
    for name, value in (
        ("task-view.json", task.public_view()),
        ("evaluation-contract.json", task.evaluation_contract()),
        ("runtime-config.json", config),
    ):
        (source / name).write_text(json.dumps(value))
    original = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    if delivery_attempt:
        with pytest.raises(RelayError, match="initial candidate delivery"):
            load_resume(source, task, config, limits)
        return
    resume = load_resume(source, task, config, limits)
    agents = ScriptedAgents(answers=(42,))
    agents.model_calls = resume.model_calls
    evaluator = DeliveryEvaluator()
    output = tmp_path / "continued"
    result = Harness(
        task,
        output,
        agents=agents,
        evaluator=evaluator,
        limits=limits,
        deadline=time.monotonic() + 30,
    ).run(resume=resume)
    assert result["status"] == "completed" and result["shutdown_confirmed"]
    assert len(evaluator.restored) == 2 and len(evaluator.evaluated) == 1
    assert result["admitted"] == len(result["history"]) == 2
    assert len(agents.calls["planner"]) == len(agents.calls["worker"]) == 1
    assert agents.calls["planner"][0]["request"]["remaining_candidates"] == 0
    assert agents.calls["worker"][0]["request"]["number"] == 2
    assert result["selection"]["attempt"] == 1
    assert (output / "delivery/answer.txt").read_text() == "42"
    assert original == {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    }


def test_saved_worker_assessed_then_next_experiment_and_delivery(tmp_path):
    source, task, config, limits = source_run(tmp_path)
    original = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    resume = load_resume(source, task, config, limits)
    agents = ScriptedAgents(answers=(42,))
    agents.model_calls = resume.model_calls
    evaluator = FakeEvaluator()
    output = tmp_path / "continued"
    result = Harness(
        task,
        output,
        agents=agents,
        evaluator=evaluator,
        limits=limits,
        deadline=time.monotonic() + 30,
    ).run(resume=resume)
    assert result["status"] == "completed", result
    assert [r["number"] for r in result["history"]] == [1, 2]
    assert [r["request"]["number"] for r in agents.calls["worker"]] == [2]
    assert agents.calls["planner"][0]["request"]["remaining_candidates"] == 1
    assert result["model_calls"] == 9  # Three historical + six new role calls.
    assert result["elapsed_seconds"] >= 5
    assert result["admitted"] == 2 and result["pending_experiments"] == []
    trail = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    resumed = next(e for e in trail if e["type"] == "run_resume")
    assert resumed["source"] == str(source) and resumed["pending_experiments"] == [1]
    assert resumed["timestamp"].endswith("+00:00")
    assert (output / "delivery/answer.txt").read_text() == "42"
    assert original == {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    }


def test_incomplete_initial_worker_restarts_empty_without_changing_source_or_saved_worker(tmp_path):
    source, task, config, limits = source_run(tmp_path)
    pair = source / "work/worker_reviewer1"
    (pair / "worker-response.json").unlink()
    (pair / "unfinished.txt").write_text("partial initial worker")
    saved_pair = source / "work/worker_reviewer2"
    (saved_pair / "output").mkdir(parents=True)
    (saved_pair / "output/answer.txt").write_text("42")
    (saved_pair / "worker-response.json").write_text('{"summary":"Saved second worker"}')
    # A nested same-name folder in another pair must not be excluded.
    (saved_pair / "worker_reviewer1").mkdir()
    (saved_pair / "worker_reviewer1/keep.txt").write_text("keep")
    (source / "sessions").mkdir()
    (source / "sessions/planner.jsonl").write_text("saved planner")
    state = json.loads((source / "result.json").read_text())
    state["admitted"] = 2
    state["pending_experiments"].append(
        {"number": 2, "instruction": "Reuse saved worker", "parent": 0, "execution": "serial"}
    )
    (source / "result.json").write_text(json.dumps(state))
    original = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    resume = load_resume(source, task, config, limits)
    assert resume.restart_workers == [1] and sorted(resume.saved_workers) == [2]
    assert "Workers to restart from empty directories: [1]" in resume.plan(limits)
    copied = tmp_path / "copied"
    copied.mkdir()
    resume.copy_to(copied)
    assert not (copied / "work/worker_reviewer1").exists()
    assert (copied / "work/worker_reviewer2/worker-response.json").read_bytes() == (
        saved_pair / "worker-response.json"
    ).read_bytes()
    assert (copied / "work/worker_reviewer2/worker_reviewer1/keep.txt").read_text() == "keep"
    assert (copied / "sessions/planner.jsonl").read_text() == "saved planner"
    agents = ScriptedAgents(answers=(42,))
    agents.model_calls = resume.model_calls
    output = tmp_path / "continued"
    result = Harness(
        task,
        output,
        agents=agents,
        evaluator=FakeEvaluator(),
        limits=limits,
        deadline=time.monotonic() + 30,
    ).run(resume=resume)
    assert result["status"] == "completed", result
    worker = agents.calls["worker"]
    assert len(worker) == 1
    assert worker[0]["request"]["number"] == 1 and worker[0]["request"]["instruction"] == "Sum"
    assert worker[0]["request"]["attempt"] == 0
    assert not (output / "work/worker_reviewer1/unfinished.txt").exists()
    assert result["admitted"] == 2 and result["model_calls"] == 8
    assert original == {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    }


@pytest.mark.parametrize("tail", ["\n", '\n{"type":"message"', ""])
def test_incomplete_worker_keeps_pair_and_native_session(tmp_path, tail):
    source, task, config, limits = source_run(tmp_path)
    pair = source / "work/worker_reviewer1"
    (pair / "worker-response.json").unlink()
    (pair / "unfinished.txt").write_text("work in progress")
    session = source / "sessions/worker_reviewer1-worker/worker.jsonl"
    session.parent.mkdir(parents=True)
    session.write_text(
        '{"type":"session","version":3,"id":"old","cwd":"/work/worker_reviewer1"}\n'
        '{"type":"message","id":"u1","parentId":null,"message":'
        '{"role":"user","content":"Sum"}}' + tail
    )
    original = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    resume = load_resume(source, task, config, limits)
    assert resume.continue_workers == {1: session} and resume.restart_workers == []
    assert "Workers to continue in native sessions: [1]" in resume.plan(limits)
    assert str(session) in resume.plan(limits)
    destination = tmp_path / "continued"
    destination.mkdir()
    resume.copy_to(destination)
    assert (destination / "work/worker_reviewer1/unfinished.txt").read_text() == "work in progress"
    assert (
        destination / "sessions/worker_reviewer1-worker/worker.jsonl"
    ).read_bytes() == session.read_bytes()
    assert original == {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    }


@pytest.mark.parametrize("content", ["", "not json\n", '{"type":"message","id":"u1"}\n'])
def test_unparseable_worker_session_falls_back_to_empty_restart(tmp_path, content):
    source, task, config, limits = source_run(tmp_path)
    (source / "work/worker_reviewer1/worker-response.json").unlink()
    session = source / "sessions/worker_reviewer1-worker/worker.jsonl"
    session.parent.mkdir(parents=True)
    session.write_text(content)
    resume = load_resume(source, task, config, limits)
    assert resume.restart_workers == [1] and resume.continue_workers == {}
    destination = tmp_path / "continued"
    destination.mkdir()
    resume.copy_to(destination)
    assert not (destination / "work/worker_reviewer1").exists()
    assert not (destination / "sessions/worker_reviewer1-worker/worker.jsonl").exists()


@pytest.mark.parametrize(
    "change", ["active", "budget", "repair", "repair_flag", "evaluation_stale", "selection"]
)
def test_reject_unsupported_or_unsafe_recovery(tmp_path, change):
    source, task, config, limits = source_run(tmp_path)
    session = source / "sessions/worker_reviewer1-worker/worker.jsonl"
    session.parent.mkdir(parents=True)
    session.write_text('{"type":"session","version":3,"id":"old"}\n')
    (source / "work/worker_reviewer1/worker-response.json").unlink()
    state = json.loads((source / "result.json").read_text())
    if change == "active":
        state["shutdown_confirmed"] = False
    elif change == "budget":
        state["model_calls"] = limits.model_calls
    elif change == "selection":
        state["selection"] = {"number": 1}
    elif change == "evaluation_stale":
        state["history"] = [{"number": 1, "evaluation_stale": True}]
    elif change == "repair_flag":
        (source / "agents/worker_reviewer1-worker/host/request.jsonl").write_text(
            '{"number":1}\n{"repair":true}\n'
        )
    else:
        (source / "agents/worker_reviewer1-worker/host/context.json").write_text(
            '{"number":1,"attempt":1}'
        )
    (source / "result.json").write_text(json.dumps(state))
    with pytest.raises(RelayError):
        load_resume(source, task, config, limits)


def test_resume_reports_source_killed_before_closing(tmp_path):
    source, task, config, limits = source_run(tmp_path)
    state = json.loads((source / "result.json").read_text())
    state.update(status="running", phase="researching", shutdown_confirmed=False)
    (source / "state.json").write_text(json.dumps(state))
    (source / "result.json").unlink()
    with pytest.raises(RelayError, match="killed before it could close and cannot be resumed"):
        load_resume(source, task, config, limits)


def test_resume_ignores_primary_and_fallback_accounts_and_retains_quota_stats(tmp_path):
    source, task, config, limits = source_run(tmp_path)
    prior = config | {
        "auth_file": "/old/agent-primary/auth.json",
        "auth_fallbacks": ["/old/agent-alternate/auth.json"],
        "roles": {"worker": {"auth_file": "/old/agent-worker/auth.json"}},
    }
    (source / "runtime-config.json").write_text(json.dumps(prior))
    state = json.loads((source / "result.json").read_text())
    state["provider_quota"] = {"switches": 2, "waits": 3, "wait_seconds": 12.5}
    (source / "result.json").write_text(json.dumps(state))
    current = config | {
        "auth_file": "/new/agent-primary/auth.json",
        "auth_fallbacks": [],
        "roles": {"worker": {"auth_file": "/new/agent-worker/auth.json"}},
    }
    resume = load_resume(source, task, current, limits)

    class QuotaAgents(ScriptedAgents):
        provider_quota = {"switches": 1, "waits": 1, "wait_seconds": 2.5}

    agents = QuotaAgents()
    agents.model_calls = resume.model_calls
    output = tmp_path / "continued"
    result = Harness(
        task,
        output,
        agents=agents,
        evaluator=FakeEvaluator(),
        limits=limits,
        deadline=time.monotonic() + 30,
    ).run(resume=resume)
    assert result["status"] == "completed"
    expected = {"switches": 3, "waits": 4, "wait_seconds": 15}
    assert result["provider_quota"] == expected
    assert json.loads((output / "result.json").read_text())["provider_quota"] == expected


def test_resume_retains_reused_evaluation_fingerprint_without_stale_marker(tmp_path):
    source, task, config, limits = source_run(tmp_path)
    state = json.loads((source / "result.json").read_text())
    record = {
        "number": 1,
        "attempt": 1,
        "candidate": str(source / "work/worker_reviewer1/output"),
        "evaluation": {"valid": True, "score": 0, "passed": True, "metrics": {}, "feedback": ""},
        "evaluation_fingerprint": {"answer.txt": "previously-recorded-sha256"},
        "accepted": True,
    }
    state.update(history=[record], pending_experiments=[])
    (source / "result.json").write_text(json.dumps(state))
    (source / "events.jsonl").write_text(
        json.dumps({"phase": "evaluation_reused", "experiment": 1, "attempt": 1}) + "\n"
    )
    resume = load_resume(source, task, config, limits)
    destination = tmp_path / "continued"
    destination.mkdir()
    copied = resume.copy_to(destination)["history"][0]
    assert copied == {
        **record,
        "candidate": str(destination / "work/worker_reviewer1/output"),
        "parent": None,  # Record predates the parent field.
        "parent_output_directory": None,
    }
    assert "evaluation_stale" not in copied


def test_legacy_request_run_is_not_resumable(tmp_path):
    source, task, config, limits = source_run(tmp_path)
    request = source / "agents/worker_2/host/request.json"
    request.parent.mkdir(parents=True)
    request.write_text('{"number":1,"attempt":0}')
    with pytest.raises(RelayError, match="legacy request.json"):
        load_resume(source, task, config, limits)


def test_resume_reads_lf_delimited_worker_requests(tmp_path):
    source, task, config, limits = source_run(tmp_path)
    request = source / "agents/worker_reviewer1-worker/host/request.jsonl"
    instruction = "Keep\u2028these\u2029paragraphs\u0085together"
    append_request(request, {"number": 1, "instruction": instruction})
    append_request(request, {"number": 1, "question": "Which input?"})
    assert request_records(request) == [
        {"number": 1},
        {"instruction": instruction},
        {"question": "Which input?"},
    ]
    resume = load_resume(source, task, config, limits)
    assert resume.saved_workers == {1: {"summary": "Already implemented"}}


def test_resume_copies_jsonl_context_for_continued_roles(tmp_path):
    source, task, config, limits = source_run(tmp_path)
    request = source / "agents/planner/host/request.jsonl"
    request.parent.mkdir(parents=True)
    request.write_text(
        '{"mode":"plan","task":{"instructions":"Sum"}}\n'
        '{"mode":"answer_question","experiment":1,"question":"Which input?"}\n'
    )
    resume = load_resume(source, task, config, limits)
    out = tmp_path / "copy"
    out.mkdir()
    resume.copy_to(out)
    assert (out / "agents/planner/host/request.jsonl").read_bytes() == request.read_bytes()


@pytest.mark.parametrize("status,expected", [("error", 0), ("ok", 2)])
def test_legacy_notification_count_only_rolls_back_unanswered_planning(tmp_path, status, expected):
    source, task, config, limits = source_run(tmp_path)
    state = json.loads((source / "result.json").read_text())
    state.update(
        admitted=2,
        planner_notified=2,
        pending_experiments=[],
        history=[{"number": 1}, {"number": 2}],
    )
    (source / "result.json").write_text(json.dumps(state))
    request = source / "agents/planner/host/request.jsonl"
    request.parent.mkdir(parents=True)
    request.write_text(
        json.dumps(
            {
                "mode": "plan",
                "remaining_candidates": 18,
                "completed_experiments": [{"number": 1}, {"number": 2}],
            }
        )
        + "\n"
    )
    (source / "events.jsonl").write_text(
        json.dumps({"type": "planning_end", "status": status}) + "\n"
    )
    assert load_resume(source, task, config, limits).notified == expected


@pytest.mark.integration
@pytest.mark.parametrize(
    "legacy_notified", [False, True], ids=["success-only-ack", "legacy-early-ack"]
)
def test_cli_resume_unanswered_planner_replays_completed_notifications(
    tmp_path, monkeypatch, legacy_notified
):
    from test_harness_flow import prepare

    prepare_request = Harness._prepare
    fail_planner = True

    def inject_failure(self, role, request, **kwargs):
        request, workspace = prepare_request(self, role, request, **kwargs)
        if role == "planner":
            request["fake_planner_unanswered"] = fail_planner
            if not fail_planner:
                request["fake_planner_response"] = (
                    {
                        "stop": False,
                        "experiments": [{"instruction": "Compute the public sum.", "parent": 0}],
                    }
                    if len(request["history"]) == 2
                    else {"stop": True, "experiments": [], "selection": 3}
                )
        return request, workspace

    monkeypatch.setattr(Harness, "_prepare", inject_failure)
    first, source, events, _, _, _, args = prepare(
        tmp_path, monkeypatch, instructions="parallel batch.", parallel=True, candidates=20
    )
    assert first["status"] == "interrupted" and first["planner_notified"] == 0
    assert [item["number"] for item in first["history"]] == [1, 2]
    assert first["pending_experiments"] == []
    if legacy_notified:
        # Reproduce the counter stored by 8331539, without changing any real run.
        first["planner_notified"] = 2
        (source / "result.json").write_text(json.dumps(first))
    original = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    prior = request_records(source / "agents/planner/host/request.jsonl")[-1]
    assert [item["number"] for item in prior["completed_experiments"]] == [1, 2]
    failed_notice = next(
        event["message"]
        for event in events
        if event["type"] == "host_message"
        and event["role"] == "planner"
        and event.get("request", {}).get("completed_experiments")
    )
    fail_planner = False
    args.out = tmp_path / "continued"
    args.resume_from = source
    result = cli.dispatch(args)
    assert result["status"] == "completed", result
    assert result["admitted"] == 3 and result["planner_notified"] == 3
    rows = request_records(args.out / "agents/planner/host/request.jsonl")
    assert len(rows) == 4
    # Row 3 is the last request at the moment the interrupted planner continues.
    current = rows[2]
    assert current["completed_experiments"] == prior["completed_experiments"]
    assert current["remaining_candidates"] == 18
    assert {"task", "response_path", "workspace", "mode"} <= current.keys()
    assert current["mode"] == "plan"
    resumed = [json.loads(line) for line in (args.out / "events.jsonl").read_text().splitlines()]
    message = next(e for e in resumed if e["type"] == "host_message" and e["role"] == "planner")
    continuation = (
        "The job was interrupted, and all background commands running at the time "
        "were terminated; their results will not arrive. Check the existing files "
        "in your working directory for completeness, then continue the current assignment."
    )
    assert message["message"] == continuation + "\n\n" + failed_notice
    assert "You are the planner" not in message["message"]
    assert message["request"] == current and message["request_line"] == 3
    observed = [
        json.loads(line)
        for line in (args.out / "work/planner/observed_requests.jsonl").read_text().splitlines()
    ]
    assert observed[-2]["remembered_findings"] == ["planned batch"]
    messages = [
        e["message"] for e in resumed if e["type"] == "host_message" and e["role"] == "planner"
    ]
    assert len(messages) == 2 and "The job was interrupted" not in messages[1]
    assert original == {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    }


@pytest.mark.integration
@pytest.mark.parametrize("selection", [2, 0], ids=["old-experiment", "fixed-baseline"])
@pytest.mark.parametrize("fingerprint", ["recorded", "legacy", "changed"])
def test_cli_resume_delivers_previously_evaluated_selection_without_rescoring(
    tmp_path, monkeypatch, selection, fingerprint
):
    from test_harness_flow import prepare

    from researchrelay.harness.evaluator import EvaluatorRunner

    prepare_request = Harness._prepare
    fail_planner = True

    def inject_response(self, role, request, **kwargs):
        request, workspace = prepare_request(self, role, request, **kwargs)
        if role == "planner":
            request["fake_planner_unanswered"] = fail_planner
            if not fail_planner:
                request["fake_planner_response"] = {
                    "stop": True,
                    "experiments": [],
                    "selection": selection,
                }
        return request, workspace

    monkeypatch.setattr(Harness, "_prepare", inject_response)
    first, source, _, _, _, _, args = prepare(
        tmp_path,
        monkeypatch,
        instructions="parallel batch.",
        parallel=True,
        candidates=20,
        baseline=True,
    )
    assert first["status"] == "interrupted" and first["pending_experiments"] == []
    assert [item["number"] for item in first["history"]] == [1, 2]
    assert all(item["accepted"] for item in first["history"])
    assert first["baseline"]["accepted"] and first["baseline"]["evaluation_fingerprint"]
    chosen = first["baseline"] if selection == 0 else first["history"][1]
    if fingerprint == "legacy":
        for record in [*first["history"], first["baseline"]]:
            record.pop("evaluation_fingerprint")
        (source / "result.json").write_text(json.dumps(first))
    elif fingerprint == "changed":
        (Path(chosen["candidate"]) / "answer.txt").write_text("999\n")
    original = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    baseline_file = Path(first["baseline"]["candidate"]) / "answer.txt"
    baseline_before = baseline_file.read_bytes()
    registered = []
    restore = EvaluatorRunner.restore_evaluation

    def capture_restore(self, candidate, evaluation):
        registered.append(candidate)
        restore(self, candidate, evaluation)

    def no_scoring(*args, **kwargs):
        pytest.fail("Resuming completed candidates must not call the scorer again")

    monkeypatch.setattr(EvaluatorRunner, "restore_evaluation", capture_restore)
    monkeypatch.setattr(EvaluatorRunner, "evaluate", no_scoring)
    fail_planner = False
    args.out = tmp_path / "continued"
    args.resume_from = source
    result = cli.dispatch(args)
    trail = [json.loads(line) for line in (args.out / "events.jsonl").read_text().splitlines()]
    candidate = (
        Path(first["baseline"]["candidate"])
        if selection == 0
        else (args.out / "work/worker_reviewer2/output")
    )
    corrections = [event for event in trail if event["type"] == "format_correction"]
    if fingerprint == "changed":
        assert candidate not in registered and len(registered) == 2
        assert result["status"] == "interrupted" and not result["delivered"]
        assert result["selection"] is None
        assert len(corrections) == 1
        assert "Candidate files changed since the recorded evaluation" in corrections[0]["issue"]
        assert "not deliverable" in corrections[0]["issue"]
    else:
        assert candidate in registered and len(registered) == 3
        assert result["status"] == "completed" and result["delivered"]
        assert result["selection"]["number"] == selection and result["admitted"] == 2
        assert result["selection"]["evaluation"] == chosen["evaluation"]
        assert result["finish_review"]["verdict"] == "approve"
        assert (args.out / "delivery/answer.txt").read_text().strip() == "42"
        assert not corrections
    assert not [event for event in trail if event["type"] == "scoring_start"]
    assert result["baseline"]["attempt"] == first["baseline"]["attempt"] == 0
    assert baseline_file.read_bytes() == baseline_before
    assert original == {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    }


@pytest.mark.integration
def test_cli_resume_real_namespace_from_worker_response(tmp_path, monkeypatch):
    from test_harness_flow import prepare

    from researchrelay.harness.agents import AgentError, PiAgents

    command = PiAgents._command
    interrupted = False

    def fail_after_response(self, session, payload, deadline, **kwargs):
        nonlocal interrupted
        result = command(self, session, payload, deadline, **kwargs)
        if session.role == "worker" and kwargs.get("settle") and not interrupted:
            interrupted = True
            raise AgentError("synthetic worker output_limit after saving response")
        return result

    monkeypatch.setattr(PiAgents, "_command", fail_after_response)
    first, source, _, _, _, _, args = prepare(tmp_path, monkeypatch)
    assert first["status"] == "interrupted" and first["history"] == []
    original = {
        p.relative_to(source): p.read_bytes()
        for p in source.rglob("*")
        if p.is_file() and not p.is_symlink()
    }
    args.out = tmp_path / "continued"
    args.resume_from = source
    result = cli.dispatch(args)
    assert result["status"] == "completed", result
    assert result["model_calls"] == 5  # planner, saved worker, reviewer, planner, final reviewer.
    assert result["continuation"]["reused_worker_responses"] == [1]
    assert (args.out / "delivery/answer.txt").read_text().strip() == "42"
    assert (
        len((args.out / "work/worker_reviewer1/worker_intervals.jsonl").read_text().splitlines())
        == 1
    )
    planner = [
        json.loads(line)
        for line in (args.out / "work/planner/observed_requests.jsonl").read_text().splitlines()
    ]
    assert planner[-1]["remembered_findings"] == ["planned batch"]
    assert original == {
        p.relative_to(source): p.read_bytes()
        for p in source.rglob("*")
        if p.is_file() and not p.is_symlink()
    }


def test_resume_of_run_frozen_before_parent_field_keeps_parent_unknown(tmp_path):
    source, task, config, limits = source_run(tmp_path)
    state = json.loads((source / "result.json").read_text())
    del state["pending_experiments"][0]["parent"]
    (source / "result.json").write_text(json.dumps(state))
    resume = load_resume(source, task, config, limits)
    agents = ScriptedAgents(answers=(42,))
    agents.model_calls = resume.model_calls
    result = Harness(
        task,
        tmp_path / "continued",
        agents=agents,
        evaluator=FakeEvaluator(),
        limits=limits,
        deadline=time.monotonic() + 30,
    ).run(resume=resume)
    assert result["status"] == "completed", result
    legacy = result["history"][0]
    assert legacy["parent"] is None and legacy["parent_output_directory"] is None
