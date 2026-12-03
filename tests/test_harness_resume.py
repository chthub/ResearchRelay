"""Closed-run continuation retains artifacts, admission and provider budgets."""

import json
import shutil
import time
from dataclasses import replace
from pathlib import Path

import pytest
from test_harness_engine import EXAMPLE, FakeEvaluator, ScriptedAgents

from researchrelay.common import RelayError
from researchrelay.deploy.freeze import frozen_contract_root, relocate
from researchrelay.harness import cli
from researchrelay.harness.engine import Harness
from researchrelay.harness.evaluator import evaluation_fingerprint
from researchrelay.harness.requests import append_request, request_records
from researchrelay.harness.resume import load_resume
from researchrelay.harness.task import Limits, Task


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
        "time_extensions": [],
        "provider_quota": {"switches": 0, "waits": 0, "wait_seconds": 0.0},
        "history": [],
        "baseline": None,
        "admitted": 1,
        "planner_notified": 0,
        "pending_experiments": [
            {
                "number": 1,
                "instruction": "Sum",
                "kind": "candidate",
                "parent": 0,
                "execution": "serial",
            }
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


@pytest.mark.parametrize("baseline_dir", ["baseline", "replacement", None])
def test_resume_requires_recorded_initial_baseline(tmp_path, baseline_dir):
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "answer.txt").write_text("42")
    replacement = tmp_path / "replacement"
    replacement.mkdir()
    (replacement / "answer.txt").write_text("99")
    task = replace(Task.load(EXAMPLE), baseline=baseline)
    source, _, config, limits = source_run(tmp_path, task)
    checkpoint = source / "result.json"
    state = json.loads(checkpoint.read_text())
    checkpoint.write_text(json.dumps(state | {
        "phase": "evaluating_baseline", "admitted": 0, "pending_experiments": [], "model_calls": 0,
    }))
    current = replace(task, baseline=tmp_path / baseline_dir if baseline_dir is not None else None)
    reason = (
        "Resume evaluator differs" if baseline_dir is None else "retain the fixed source baseline"
    )
    with pytest.raises(RelayError, match=reason):
        load_resume(source, current, config, limits)


@pytest.mark.parametrize("when", ["scored", "under_review"])
def test_resume_reviews_scored_selection_without_rescoring(tmp_path, when):
    class InterruptResearch(ScriptedAgents):
        def reply(self, role, request, **kwargs):
            if when == "scored" and role == "planner" and request["history"]:
                raise RelayError("Interrupted after scoring")
            if when == "under_review" and role == "experiment_reviewer":
                original.deadline = time.monotonic() - 1
            return super().reply(role, request, **kwargs)

    fixture, task, config, limits = source_run(tmp_path / "fixture")
    limits = replace(limits, candidates=1)
    source = tmp_path / "original"
    source.mkdir()
    for name in ("runtime-config.json", "task-view.json", "evaluation-contract.json"):
        shutil.copyfile(fixture / name, source / name)
    original = Harness(
        task, source, evaluator=FakeEvaluator(), limits=limits,
        agents=InterruptResearch(selection=1, proposals=[
            {"stop": False, "experiments": [
                {"kind": "candidate", "parent": 0, "instruction": "A"},
            ]},
        ]), deadline=time.monotonic() + limits.seconds,
    )
    first = original.run()
    assert first["status"] == "interrupted" and first["history"][0]["status"] == when
    assert not (source / "delivery").exists()
    if when == "under_review":
        assert first["error"]["type"] == "TimeoutError" and first["requested_selection"] == 1

    continued_evaluator, continued_agents = FakeEvaluator(), ScriptedAgents(selection=1)
    continued = Harness(
        task, tmp_path / "continued", agents=continued_agents, evaluator=continued_evaluator,
        limits=limits, deadline=time.monotonic() + limits.seconds,
    ).run(resume=load_resume(source, task, config, limits))
    assert continued["status"] == "completed", continued
    assert continued["selection"]["status"] == "accepted"
    assert not continued_evaluator.evaluated and not continued_agents.calls["worker"]
    assert len(continued_agents.calls["experiment_reviewer"]) == 1
    assert len(continued_agents.calls["planner"]) == int(when == "scored")


def test_resume_retries_first_finish_review_without_planning_or_scoring(tmp_path):
    class InterruptedFinish(ScriptedAgents):
        def reply(self, role, request, **kwargs):
            if role == "finish_reviewer":
                raise RelayError("Finish reviewer exited")
            return super().reply(role, request, **kwargs)

    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "answer.txt").write_text("42")
    task = replace(Task.load(EXAMPLE), baseline=baseline)
    source, _, config, limits = source_run(tmp_path, task)
    (source / "result.json").unlink()
    evaluator = FakeEvaluator()
    original = Harness(
        task, source, evaluator=evaluator, limits=limits,
        agents=InterruptedFinish(proposals=[{"stop": True, "experiments": [], "selection": 0}]),
        deadline=time.monotonic() + limits.seconds,
    ).run()
    assert original["status"] == "interrupted" and original["selection"]["number"] == 0
    assert (source / "deliveries/0/answer.txt").is_file()

    continued_evaluator, continued_agents = FakeEvaluator(), ScriptedAgents()
    continuation = Harness(
        task, tmp_path / "continued",
        agents=continued_agents, evaluator=continued_evaluator, limits=limits,
        deadline=time.monotonic() + limits.seconds,
    ).run(resume=load_resume(source, task, config, limits))
    assert continuation["delivered"]
    assert not continued_agents.calls["planner"] and not continued_evaluator.evaluated
    assert not (source / "delivery").exists()


@pytest.mark.parametrize("change", ["content", "symlink", "after_preflight"])
def test_resume_rejects_changed_selection_without_checkpoint(tmp_path, change):
    class InterruptedFinish(ScriptedAgents):
        def reply(self, role, request, **kwargs):
            if role == "finish_reviewer":
                raise RelayError("Finish reviewer exited")
            return super().reply(role, request, **kwargs)

    source, task, config, limits = source_run(tmp_path)
    limits = replace(limits, candidates=1)
    deadline = time.monotonic() + limits.seconds
    original = Harness(
        task, source, agents=InterruptedFinish(), evaluator=FakeEvaluator(),
        limits=limits, deadline=deadline,
    ).run()
    assert original["status"] == "interrupted" and original["admitted"] == 1
    resume = load_resume(source, task, config, limits) if change == "after_preflight" else None
    candidate = Path(original["selection"]["candidate"])
    if change == "symlink":
        (candidate / "optional.txt").symlink_to("answer.txt")
    else:
        (candidate / "answer.txt").write_text("99")
    if resume is None:
        with pytest.raises(RelayError, match="Selection 1 is not deliverable"):
            load_resume(source, task, config, limits)
    else:
        continuation = tmp_path / "continued"
        result = Harness(
            task, continuation, agents=ScriptedAgents(), evaluator=FakeEvaluator(),
            limits=limits, deadline=deadline,
        ).run(resume=resume)
        assert result["status"] == "interrupted"
        assert "Selection 1 is not deliverable" in result["error"]["message"]
        assert not (continuation / "result.json").exists()
    assert json.loads((source / "result.json").read_text()) == original


def test_resume_requires_evaluation_contract(tmp_path):
    source, task, config, limits = source_run(tmp_path)
    (source / "evaluation-contract.json").unlink()
    with pytest.raises(RelayError, match="source run has no evaluation-contract.json"):
        load_resume(source, task, config, limits)


def load_frozen_task(path: Path) -> Task:
    return Task.load(path, contract_root=frozen_contract_root(path))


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
        generate=["/bin/generate"],
        finalize=["/bin/finalize"],
        delivery_inputs={"delivery": str(delivery_input)},
        parameters={"count": 1},
    )
    path.write_text(json.dumps(value))
    source, _, config, limits = source_run(tmp_path, load_frozen_task(path))
    contract = json.loads((source / "evaluation-contract.json").read_text())
    assert contract["directory"] == "source/evaluator"
    assert contract["inputs"] == {"numbers": "task/numbers.txt"}
    assert contract["private_inputs"] == {"expected": "task/private/expected.txt"}
    return source, path, value, config, limits


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("command", ["/bin/different-score"]),
        ("generate", ["/bin/different-generate"]),
        ("finalize", ["/bin/different-finalize"]),
        ("parameters", {"count": True}),
        ("private_inputs", {"other": "private/expected.txt"}),
        ("private_inputs", {"expected": "private/other.txt"}),
        ("delivery_inputs", {}),
        ("delivery_inputs", {"delivery": "numbers.txt"}),
        ("directory", "other-evaluator"),
        ("inputs", {"numbers": "evaluator-input.txt"}),
    ],
)
def test_resume_rejects_changed_evaluator(frozen_evaluation, field, replacement):
    source, path, value, config, limits = frozen_evaluation
    target = value if field == "inputs" else value["evaluator"]
    if field == "directory":
        (path.parent / replacement).mkdir()
    target[field] = replacement
    path.write_text(json.dumps(value))
    with pytest.raises(RelayError, match="evaluator differs"):
        load_resume(source, load_frozen_task(path), config, limits)


def test_resume_rejects_evaluator_code_changed_in_place(frozen_evaluation):
    source, path, value, config, limits = frozen_evaluation
    script = Path(value["evaluator"]["directory"]) / "evaluate.py"
    script.write_text(script.read_text() + "\n# Changed scorer\n")
    with pytest.raises(RelayError, match="evaluator differs"):
        load_resume(source, load_frozen_task(path), config, limits)


def test_resume_ignores_evaluator_bytecode_and_data_changes(tmp_path):
    package = tmp_path / "package"
    shutil.copytree(EXAMPLE.parent, package)
    path = package / "task.json"
    value = json.loads(path.read_text())
    data = package / "evaluator/data"
    data.mkdir()
    (data / "numbers.txt").write_text("1")
    value["evaluator"]["private_inputs"]["data"] = "evaluator/data"
    path.write_text(json.dumps(value))
    source, task, config, limits = source_run(tmp_path, Task.load(path))
    (data / "numbers.txt").write_text("2")
    (package / "private/expected.txt").write_text("2")
    cache = package / "evaluator/__pycache__"
    cache.mkdir(exist_ok=True)
    (cache / "ignored.txt").write_text("cache contents")
    (cache.parent / "evaluate.pyc").write_bytes(b"bytecode")
    assert load_resume(source, task, config, limits).saved_workers == {
        1: {"summary": "Already implemented"}
    }


def test_resume_accepts_rebound_frozen_evaluator(frozen_evaluation):
    source, path, value, config, limits = frozen_evaluation
    package = path.parents[1]
    moved = package.with_name("new-package")
    shutil.copytree(package, moved)
    new_task = moved / "task/task.json"
    new_task.write_text(json.dumps(relocate(value, package, moved)))
    shutil.rmtree(package)
    resume = load_resume(source, load_frozen_task(new_task), config, limits)
    assert resume.saved_workers == {1: {"summary": "Already implemented"}}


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
    assert result["model_calls"] == 8  # Three historical + five new role calls.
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


@pytest.mark.parametrize(
    "response", [None, b'{"summary":', b"\xff", b'{"summary": []}', "missing-output"]
)
def test_incomplete_initial_worker_restarts_empty_without_changing_source_or_saved_worker(
    tmp_path, response
):
    source, task, config, limits = source_run(tmp_path)
    pair = source / "work/worker_reviewer1"
    if response is None:
        (pair / "worker-response.json").unlink()
    elif response == "missing-output":
        (pair / "output/answer.txt").unlink()
    else:
        (pair / "worker-response.json").write_bytes(response)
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
        {
            "number": 2,
            "instruction": "Reuse saved worker",
            "kind": "candidate",
            "parent": 0,
            "execution": "serial",
        }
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
    assert result["admitted"] == 2 and result["model_calls"] == 7
    assert original == {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    }


def test_resume_uses_closed_checkpoint_with_truncated_event_tail(tmp_path):
    source, task, config, limits = source_run(tmp_path)
    (source / "events.jsonl").write_bytes(b'{"type":"planning_end"}\n{"type":"worker')
    resume = load_resume(source, task, config, limits)
    assert resume.notified == 0 and resume.saved_workers == {1: {"summary": "Already implemented"}}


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


def test_empty_worker_session_falls_back_to_empty_restart(tmp_path):
    source, task, config, limits = source_run(tmp_path)
    (source / "work/worker_reviewer1/worker-response.json").unlink()
    session = source / "sessions/worker_reviewer1-worker/worker.jsonl"
    session.parent.mkdir(parents=True)
    session.write_text("")
    reviewer = source / "sessions/worker_reviewer1-reviewer/reviewer.jsonl"
    reviewer.parent.mkdir()
    reviewer.write_text('{"type":"session","id":"rejected-review"}\n')
    for role in ("worker", "reviewer"):
        (source / "agents" / f"worker_reviewer1-{role}" / "pi-home").mkdir(
            parents=True, exist_ok=True
        )
        (source / "agents" / f"worker_reviewer1-{role}" / "pi-home/sessions").symlink_to(
            source / "sessions" / f"worker_reviewer1-{role}", target_is_directory=True
        )
    request = source / "agents/worker_reviewer1-reviewer/host/request.jsonl"
    request.parent.mkdir()
    request.write_text('{"number":1}\n')
    resume = load_resume(source, task, config, limits)
    assert resume.restart_workers == [1] and resume.continue_workers == {}
    destination = tmp_path / "continued"
    destination.mkdir()
    resume.copy_to(destination)
    assert not (destination / "work/worker_reviewer1").exists()
    for role in ("worker", "reviewer"):
        assert not (destination / "sessions" / f"worker_reviewer1-{role}").exists()
        assert not (destination / "agents" / f"worker_reviewer1-{role}").exists()
    assert session.read_text() == "" and reviewer.is_file()


@pytest.mark.parametrize(
    "change", ["active", "budget", "evaluation_stale", "selection"]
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
    (source / "result.json").write_text(json.dumps(state))
    with pytest.raises(RelayError):
        load_resume(source, task, config, limits)


def test_resume_reports_source_killed_before_closing(tmp_path):
    source, task, config, limits = source_run(tmp_path)
    state = json.loads((source / "result.json").read_text())
    state.update(status="running", phase="researching", shutdown_confirmed=False)
    (source / "state.json").write_text(json.dumps(state))
    (source / "result.json").unlink()
    with pytest.raises(RelayError, match=r"no closed result\.json"):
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
        "parent": 0,
        "parent_output_directory": "/materials/baseline",
        "candidate": str(source / "work/worker_reviewer1/output"),
        "evaluation": {"valid": True, "score": 0, "passed": True, "metrics": {}, "feedback": ""},
        "evaluation_fingerprint": evaluation_fingerprint(
            task, source / "work/worker_reviewer1/output"
        ),
        "status": "accepted",
    }
    state.update(history=[record], pending_experiments=[])
    (source / "result.json").write_text(json.dumps(state))
    (source / "events.jsonl").write_text(
        json.dumps({"phase": "evaluation_reused", "experiment": 1, "attempt": 1}) + "\n"
    )
    resume = load_resume(source, task, config, limits)
    destination = tmp_path / "continued"
    destination.mkdir()
    harness = Harness(
        task, destination, agents=ScriptedAgents(), evaluator=FakeEvaluator(),
        limits=limits, deadline=time.monotonic() + 30,
    )
    harness._restore(resume)
    copied = harness.history[0]
    assert copied == {
        **record,
        "candidate": str(destination / "work/worker_reviewer1/output"),
    }
    assert "evaluation_stale" not in copied


@pytest.mark.parametrize("suffix", ["", "\ud83d"])
def test_resume_reads_lf_delimited_worker_requests(tmp_path, suffix):
    source, task, config, limits = source_run(tmp_path)
    request = source / "agents/worker_reviewer1-worker/host/request.jsonl"
    instruction = "Keep\u2028these\u2029paragraphs\u0085together"
    append_request(request, {"number": 1, "instruction": instruction + suffix})
    append_request(request, {"number": 1, "question": "Which input?"})
    assert request_records(request) == [
        {"number": 1},
        {"instruction": instruction + ("?" if suffix else "")},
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


@pytest.mark.integration
def test_cli_resume_unanswered_planner_replays_completed_notifications(tmp_path, monkeypatch):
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
                        "experiments": [
                            {
                                "instruction": "Compute the public sum.",
                                "kind": "candidate",
                                "parent": 0,
                            }
                        ],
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
    assert {"task", "workspace", "mode"} <= current.keys()
    assert current["mode"] == "plan"
    resumed = [json.loads(line) for line in (args.out / "events.jsonl").read_text().splitlines()]
    message = next(e for e in resumed if e["type"] == "host_message" and e["role"] == "planner")
    assert message["message"].startswith("The run was interrupted")
    assert "Experiment 1 finished; see the earlier result." in message["message"]
    assert "Experiment 1 finished." in failed_notice
    assert "Task:" not in message["message"]
    assert message["request"] == current and message["request_line"] == 3
    observed = [
        json.loads(line)
        for line in (args.out / "work/planner/observed_requests.jsonl").read_text().splitlines()
    ]
    assert observed[-2]["remembered_findings"] == ["planned batch"]
    messages = [
        e["message"] for e in resumed if e["type"] == "host_message" and e["role"] == "planner"
    ]
    assert len(messages) == 2 and "The run was interrupted" not in messages[1]
    assert original == {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    }


@pytest.mark.integration
@pytest.mark.parametrize("selection", [2, 0], ids=["old-experiment", "fixed-baseline"])
@pytest.mark.parametrize("fingerprint", ["recorded", "missing", "changed"])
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
    assert all(item["status"] == "scored" for item in first["history"])
    assert first["baseline"]["status"] == "accepted" and first["baseline"]["evaluation_fingerprint"]
    chosen = first["baseline"] if selection == 0 else first["history"][1]
    if fingerprint == "missing":
        chosen.pop("evaluation_fingerprint")
        (source / "result.json").write_text(json.dumps(first))
    elif fingerprint == "changed":
        (Path(chosen["candidate"]) / "answer.txt").write_text("999\n")
    original = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    baseline_file = Path(first["baseline"]["candidate"]) / "answer.txt"
    baseline_before = baseline_file.read_bytes()
    def no_scoring(*args, **kwargs):
        pytest.fail("Resuming completed candidates must not call the scorer again")

    monkeypatch.setattr(EvaluatorRunner, "evaluate", no_scoring)
    fail_planner = False
    args.out = tmp_path / "continued"
    args.resume_from = source
    result = cli.dispatch(args)
    trail = [json.loads(line) for line in (args.out / "events.jsonl").read_text().splitlines()]
    corrections = [event for event in trail if event["type"] == "format_correction"]
    if fingerprint != "recorded":
        assert result["status"] == "interrupted" and not result["delivered"]
        assert result["selection"] is None
        rejected = result["baseline"] if selection == 0 else result["history"][1]
        reason = (
            "Evaluation has no fingerprint"
            if fingerprint == "missing"
            else "Candidate files changed since the recorded evaluation"
        )
        assert rejected["status"] != "accepted" and rejected["delivery_error"] == reason
        assert len(corrections) == 2  # The scripted planner submits the same selection again.
        assert all(reason in event["issue"] for event in corrections)
        assert all("not deliverable" in event["issue"] for event in corrections)
    else:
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
