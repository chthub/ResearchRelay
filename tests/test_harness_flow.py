"""Actual CLI -> PiAgents -> bwrap -> evaluator; fake Pi, zero model requests."""

import dataclasses
import json
import os
import shutil
import signal
import sys
import time
import venv
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from harness_role_helpers import feed_scripted_requests

from researchrelay import memguard
from researchrelay.common import RelayError
from researchrelay.harness import agents, cli
from researchrelay.harness.requests import HOST_FIELDS, request_records
from researchrelay.harness.role_runtime import RuntimeContext, RuntimeRegistry
from researchrelay.harness.task import RESPONSE_FIELDS, selected_result
from researchrelay.runtime.providers import ProviderResources

PROJECT = Path(__file__).parents[1]
FIXTURES = PROJECT / "tests/fixtures/harness_flow"
pytestmark = pytest.mark.integration


def test_venv_console_script_runs_in_worker_sandbox(tmp_path):
    runtime = tmp_path / "venv"
    venv.EnvBuilder(symlinks=True).create(runtime)
    console = runtime / "bin/relay-console"
    console.write_text(f"#!{runtime}/bin/python\nimport sys\nprint(sys.prefix)\n")
    console.chmod(0o755)
    work = tmp_path / "work/worker_reviewer1"
    work.mkdir(parents=True)
    logs = tmp_path / "logs"
    handle = RuntimeRegistry().launch(
        RuntimeContext(
            instance_id="worker_reviewer1-worker",
            workspace=work,
            logs=logs,
            runtime_env=runtime,
            command=("/bin/bash", "-c", "relay-console"),
            deadline=time.monotonic() + 10,
            rpc=False,
            workspace_writable=True,
            shared_workspace=work.parent,
        )
    )
    try:
        assert handle.process is not None
        code = handle.process.wait(timeout=10)
    finally:
        handle.dispose()
    assert code == 0, (logs / "stderr.log").read_text()
    assert (logs / "trajectory.jsonl").read_text().strip() == str(runtime)


def _json(path, value):
    path.write_text(json.dumps(value))


def prepare(
    tmp_path,
    monkeypatch,
    *,
    instructions="",
    generated=False,
    parallel=False,
    calls=30,
    candidates=1,
    baseline=False,
    memory_guard=True,
    loop=None,
    seconds=40,
    gpu=None,
):
    modules = tmp_path / "node_modules"
    fake = modules / "@earendil-works/pi-coding-agent/dist/bundle/cli.js"
    fake.parent.mkdir(parents=True)
    shutil.copyfile(FIXTURES / "fake_pi.cjs", fake)
    feed_scripted_requests(monkeypatch, modules)
    task = tmp_path / "task"
    shutil.copytree(PROJECT / "tests/fixtures/sum", task)
    value = json.loads((task / "task.json").read_text())
    value["instructions"] += " " + instructions
    if "Score the study" in instructions:
        value["report_metrics"].append("control_gain")
    if baseline:
        reference = tmp_path / "baseline"
        reference.mkdir()
        (reference / "answer.txt").write_text("42\n")
        value["baseline"] = str(reference)
    value["role_instructions"] = {role: f"Only {role} guidance." for role in RESPONSE_FIELDS}
    shutil.copyfile(FIXTURES / "score.py", task / "evaluator/evaluate.py")
    if generated:
        (task / "numbers.txt").write_text("1\n2\n3\n")
        (task / "private/expected.txt").write_text("6\n")
        (task / "final-numbers.txt").write_text("10\n20\n30\n")
        program = ["/opt/venv/bin/python", "-I", "/inputs/candidate/solve.py"]
        value["outputs"] = ["solve.py"]
        value["delivery_outputs"] = ["prediction.txt"]
        value["evaluator"].update(
            generate=program,
            finalize=program,
            delivery_inputs={"final_numbers": str(task / "final-numbers.txt")},
        )
    _json(task / "task.json", value)
    snapshot = tmp_path / "models.json"
    _json(snapshot, {"providers": {"openai-codex": {"models": [{"id": "gpt-6.1-sol"}]}}})
    runtime = tmp_path / "runtime.json"
    _json(
        runtime,
        {
            "provider": "openai-codex",
            "model": "gpt-6.1-sol",
            "thinking": "high",
            "snapshot": str(snapshot),
            "runtime_env": sys.prefix,
            "node_modules": str(modules),
            "cpus": 2 if parallel else 1,
            "max_workers": 2 if parallel else 1,
            "memory_guard": memory_guard,
            "seconds": seconds,
            "candidates": candidates,
            "model_calls": calls,
            **({"gpu": gpu} if gpu is not None else {}),
        },
    )
    handles, launches, released = [], [], []

    @contextmanager
    def provider(run, config, **kwargs):
        assert config["provider"] == "openai-codex"
        try:
            yield ProviderResources()
        finally:
            released.append(run)

    launch = RuntimeRegistry.launch

    def capture(self, context):
        for previous in handles:
            if previous.context.workspace == context.workspace:
                assert previous.closure is not None and previous.process.poll() is not None
        handle = launch(self, context)
        handles.append(handle)
        launches.append((context, handle, os.sched_getaffinity(0)))
        return handle

    monkeypatch.setattr(agents, "provider_runtime", provider)
    monkeypatch.setattr(RuntimeRegistry, "launch", capture)
    out = tmp_path / "run"
    args = cli.parser().parse_args(
        [
            "run",
            "--task",
            str(task / "task.json"),
            "--runtime",
            str(runtime),
            "--out",
            str(out),
            "--approve",
            *(["--loop", loop] if loop is not None else []),
        ]
    )
    result = cli.dispatch(args)
    assert result["shutdown_confirmed"], result
    assert handles and all(h.closure is not None and h.process.poll() is not None for h in handles)
    assert json.loads((out / "result.json").read_text()) == result
    assert cli.dispatch(cli.parser().parse_args(["status", "--run", str(out)])) == result
    assert not (out / "candidates").exists()
    assert "best" not in result
    for context, *_ in launches:
        if not context.rpc:
            continue
        targets = {mount.target for mount in context.mounts}
        assert not any(p.startswith("/materials/host") for p in targets)
        assert "/opt/harness/harness-bridge" in {target for _, target in context.extra_ro}
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    assert all(e["timestamp"].endswith("+00:00") for e in events)
    messages = [e for e in events if e["type"] == "host_message"]
    assert messages and all(e["message"] == e["command"]["message"] for e in messages)
    assert not any(e["message"].startswith("/__harness_ready") for e in messages)
    assert all(e["system_prompt"] and e["request_line"] for e in messages)
    message_roles = {e["role"] for e in messages}
    if loop == "single":
        assert message_roles == {"worker"}
    else:
        assert {"planner", "worker"} <= message_roles
    for e in messages:
        assert (out / "agents" / e["instance"] / "host/prompt.md").read_text() == e["system_prompt"]
        rows = request_records(Path(e["request_path"]))
        assert rows[e["request_line"] - 1] == e["request"]
        context = {}
        for row in rows[: e["request_line"]]:
            context.update(row)
        assert context["workspace"].startswith("/work/")
        if e["role"] == "worker":
            assert e["experiment"] == context.get("number")
    types = {e["type"] for e in events}
    assert "model_request" in types
    if result["status"] == "completed":
        assert {"scoring_start", "scoring_end"} <= types
        if generated:
            assert {"generation_start", "generation_end"} <= types
    observations = [
        json.loads(line)
        for path in (
            *(out / "work").rglob("observed_requests.jsonl"),
            *(out / "agents").glob("*-reviewer/pi-home/observed_requests.jsonl"),
        )
        for line in path.read_text().splitlines()
    ]
    for observed in observations:
        req, role = observed["request"], observed["role"]
        assert req["task"]["role_instruction"] == f"Only {role} guidance."
        assert "private_inputs" not in json.dumps(req)
        assert req["workspace"].startswith("/work/")
        assert "response_path" not in req
        if role == "worker":
            assert observed["session"]["file"] == "/pi/shared-sessions/worker.jsonl"
        if role in ("planner", "experiment_reviewer"):
            assert observed["session"]["directory"] == "/pi/shared-sessions"
    from researchrelay.harness.builtin_audit import audit

    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()
    audit_report = audit(out, audit_dir)
    assert audit_report["totals"]["requests"] == result["model_calls"]
    return result, out, events, observations, launches, released, args


@pytest.fixture
def fake_gpu(monkeypatch):
    from test_harness_gpu import GPU, FakeBackend

    backend = FakeBackend()
    monkeypatch.setattr("researchrelay.harness.gpu.make_backend", lambda _config: backend)
    return GPU


@pytest.fixture
def single_run(tmp_path, monkeypatch, fake_gpu):
    return prepare(
        tmp_path, monkeypatch, loop="single", candidates=2, generated=True,
        gpu=fake_gpu, instructions="Use the fake GPU backend",
    )


def test_single_loop_scores_twice_selects_and_delivers(single_run):
    result, out, events, observations, launches, _, args = single_run
    assert cli.exit_code(args, result) == 0, result
    assert result["delivered"]
    assert [item["evaluation"]["score"] for item in result["history"]] == [0, -1]
    assert result["selection"] == result["history"][1]
    assert (out / "delivery/prediction.txt").read_text() == "61\n"
    assert [p.name for p in (out / "delivery").iterdir()] == ["prediction.txt"]
    assert all((Path(row["candidate"]) / "solve.py").is_file() for row in result["history"])
    assert (out / "work/single/output/solve.py").read_text() == "unscored edits"
    assert sum(context.rpc for context, *_ in launches) == 1
    assert len(observations) == 1
    worker = json.loads((out / "agents/single-worker/host/role.json").read_text())
    assert "run_gpu" in worker["tools"]
    types = {e["type"] for e in events}
    assert {"gpu_job_queued", "scoring_end", "delivery_start", "delivery_end"} <= types
    assert not types & {"planning_start", "review_start", "final_review_start"}
    initial = next(e["message"] for e in events if e["type"] == "host_message")
    assert "Only worker guidance." in initial
    assert not {"planner_mode", "finish_review"} & result.keys()


def test_single_loop_time_up_without_choice_does_not_deliver(tmp_path, monkeypatch):
    result, out, *_ = prepare(
        tmp_path, monkeypatch, loop="single", seconds=6, instructions="Wait out the budget",
    )
    assert result["status"] == "interrupted" and "deadline" in result["error"]["message"].lower()
    assert result["history"][0]["evaluation"]["valid"]
    assert result["selection"] is None and not result["delivered"]
    assert not (out / "delivery").exists()


def test_single_loop_sends_one_notice_at_ten_percent(tmp_path, monkeypatch):
    # Advance the runner clock as soon as fake Pi starts, without waiting for real wall time.
    notice_at = None
    poll = agents.PiAgents._poll
    seconds = 40

    def observe(self, session):
        nonlocal notice_at
        observed = poll(self, session)
        if session.handle.state.agent_starts and notice_at is None:
            notice_at = self.deadline - 0.10 * seconds
        return observed

    monkeypatch.setattr(agents.PiAgents, "_poll", observe)
    monkeypatch.setattr(agents, "time", SimpleNamespace(
        time=time.time, sleep=time.sleep,
        monotonic=lambda: max(time.monotonic(), notice_at or 0),
    ))
    result, _, events, *_ = prepare(
        tmp_path, monkeypatch, loop="single", candidates=2, seconds=seconds,
        instructions="Wait for the deadline notice",
    )
    assert result["status"] == "completed", result
    start, notice = [e for e in events if e["type"] == "host_message"]
    sentence = (
        "The run ends when the time is up; without a selected candidate nothing is delivered."
    )
    assert sentence in start["message"] and sentence in notice["message"]
    assert "Run budget: " in start["message"] and "Run time left: " in start["message"]
    assert notice["message"].startswith("Run time left:")
    assert notice["command"]["streamingBehavior"] == "steer"
    assert (Path(result["selection"]["candidate"]) / "answer.txt").read_text() == "43\n"


def test_dashboard_model_loads_single_loop(single_run):
    from researchrelay.dashboard.model import run as views
    from researchrelay.dashboard.profile import Profiles
    from researchrelay.dashboard.registry import Run

    _, out, *_ = single_run
    run = Run(out.name, out, None)
    overview = views.summary(run, Profiles())
    assert overview["result"]["selected"] == 2 and overview["result"]["delivered"]
    assert [(row["n"], row["score"]) for row in overview["experiments"]] == [(1, 0), (2, -1)]
    assert [role["role"] for role in run.facts()["roles"]] == ["worker"]
    assert views.session_view(run, "single-worker", None, 0)["files"] == ["worker.jsonl"]
    assert set(views.config_view(run, Profiles())["roles"]) == {"worker"}


@pytest.mark.parametrize("mode", ["sum-success", "generated-repair", "retries-exhausted"])
def test_cli_real_sandbox_closed_loop(tmp_path, monkeypatch, mode, fake_gpu):
    generated = mode == "generated-repair"
    exhausted = mode == "retries-exhausted"
    instructions = (
        "Request one delivery repair."
        if generated
        else "Always request revision."
        if exhausted
        else "Use the fake GPU backend"
    )
    calls = 10 if generated else 7 if exhausted else 5
    result, out, events, observations, launches, released, args = prepare(
        tmp_path, monkeypatch, instructions=instructions, generated=generated, calls=calls,
        gpu=fake_gpu if mode == "sum-success" else None,
    )
    opening = next(
        e["message"] for e in events if e["type"] == "host_message" and e["role"] == "planner"
    )
    if mode == "sum-success":
        assert any(e["type"] == "gpu_job_queued" for e in events)
        assert "run_gpu limits per job: GPU count 1, time 3 minutes." in opening
        assert "Maximum GPU jobs per experiment: 2." in opening
        assert "Maximum unfinished GPU jobs per experiment: 1." in opening
        assert "Run GPU budget: 0.05 GPU-hours." in opening
    else:
        assert "GPU" not in opening
    assert result["model_calls"] == calls, result
    contract = json.loads((out / "evaluation-contract.json").read_text())
    assert contract["directory"] == "evaluator"
    assert contract["private_inputs"] == {"expected": "private/expected.txt"}
    for context, *_ in launches:
        if context.rpc:
            assert context.shared_workspace == out / "work"
            assert all(
                not out.is_relative_to(source)
                for source in [
                    *(mount.source for mount in context.mounts),
                    *(source for source, _ in context.extra_ro),
                ]
            )
    assert len(released) == calls - int(exhausted)  # The reselection reuses the planner process.
    assert cli.exit_code(args, result) == (1 if exhausted else 0)
    if exhausted:
        assert result["status"] == "interrupted"  # No valid candidate/baseline for selection=0.
        assert not result["delivered"] and result["selection"] is None
    else:
        assert result["status"] == "completed" and result["delivered"] and result["goal_met"]
        assert result["selection"]["number"] == 1
        delivered = out / "delivery" / ("prediction.txt" if generated else "answer.txt")
        assert delivered.read_text().strip() == ("60" if generated else "42")
    assert len(result["history"]) == 1  # Repairs overwrite the current experiment result.
    latest = result["history"][0]
    pair = out / "work/worker_reviewer1"
    assert Path(latest["candidate"]) == pair / "output"
    assert latest["attempt"] == (2 if generated else 1 if exhausted else 0)
    reviews = [e["latest"] for e in events if e["phase"] == "reviewed"]
    assert len(reviews) == (3 if generated else 2 if exhausted else 1)
    assert len({r["candidate"] for r in reviews}) == 1  # Same physical folder on every repair.
    assert (pair / "review.json").is_file() and (pair / "evaluation.json").is_file()
    assert json.loads((pair / "review.json").read_text())["verdict"] == (
        "revise" if exhausted else "approve"
    )
    planner = [o for o in observations if o["role"] == "planner"]
    assert "remaining_candidates" in planner[-1]["request"]
    assert "history" not in planner[-1]["request"]
    completed = planner[1]["request"]["completed_experiments"][0]
    assert completed["score"] == (-1 if generated else 0)
    assert completed["status"] == "scored" and "review" not in completed
    if exhausted:
        assert planner[-1]["request"]["review_updates"][0]["status"] == "not_accepted"
    planner_message = next(
        e["message"] for e in events
        if e["type"] == "host_message" and e["role"] == "planner"
        and e["request"].get("completed_experiments")
    )
    assert "Not reviewed yet." in planner_message
    assert completed["evaluation_path"] in planner_message
    first_review = next(
        e for e in events if e["type"] == "host_message" and e["role"] == "experiment_reviewer"
    )
    assert "The files are unchanged since scoring." in first_review["message"]
    assert first_review["request"]["deferred"]
    assert (
        sorted(p.name for p in (out / "agents").iterdir())
        == ["finish_reviewer", "planner", "worker_reviewer1-reviewer", "worker_reviewer1-worker"]
        if not exhausted
        else sorted(p.name for p in (out / "agents").iterdir())
        == ["planner", "worker_reviewer1-reviewer", "worker_reviewer1-worker"]
    )
    for request in (out / "agents").glob("*/host/request.jsonl"):
        rows = request_records(request)
        assert all(not HOST_FIELDS.intersection(row) for row in rows)
        assert all("task" not in row for row in rows[1:])
        if request.parents[1].name.endswith(("-worker", "-reviewer")):
            assert len(rows) == latest["attempt"] + 1
        if request.parents[1].name.endswith("-reviewer") and len(rows) > 1:
            assert rows[1]["incremental"] and rows[1]["prior_findings"]["verdict"] == "revise"
    if generated:
        final_rows = request_records(out / "agents/finish_reviewer/host/request.jsonl")
        assert len(final_rows) == 2 and final_rows[1]["prior_findings"]["verdict"] == "revise"
        assert "selection" not in final_rows[1] and "task" not in final_rows[1]
        assert final_rows[0]["evaluation_path"] == "/work/worker_reviewer1/evaluation.json"
        final_obs = [o for o in observations if o["role"] == "finish_reviewer"]
        assert len(final_obs[1]["remembered_findings"]) == 1
    if generated or exhausted:
        requests = [o for o in observations if o["role"] == "worker"]
        assert requests[1]["request"]["repair"]["verdict"] == "revise"
        assert requests[0]["request"]["workspace"] == requests[1]["request"]["workspace"]
        assert requests[1]["request"]["evaluation_path"] == "/work/worker_reviewer1/evaluation.json"
        for index, observation in enumerate(requests):
            assert len(observation["remembered_findings"]) == index
        worker_messages = [
            e
            for e in events
            if e["type"] == "host_message"
            and e["role"] == "worker"
            and e["request"].get("repair")
            and not e["message"].startswith("/")
        ]
        assert len(worker_messages) == len(requests) - 1
        for event in worker_messages:
            req = event["request"]
            assert req["repair"]["feedback"] in event["message"]
            assert "/work/worker_reviewer1/evaluation.json" in event["message"]
            assert "Assignment:" not in event["message"]
            assert "without changing the hypothesis" in event["message"]
            assert "interrupted" not in event["message"]
        if generated:
            assert len(requests) == 3  # Ordinary repair, then final implementation repair.
            assert "Clarify source evidence" in worker_messages[-1]["message"]
        review_obs = [o for o in observations if o["role"] == "experiment_reviewer"]
        assert review_obs[0]["remembered_findings"] == []
        assert review_obs[1]["remembered_findings"] == [reviews[0]["review"]["feedback"]]
    if generated:
        development = [
            e["latest"]["evaluation"]["metrics"]["absolute_error"]
            for e in events
            if e["phase"] == "reviewed"
        ]
        assert development == [1, 0, 0]  # Overwrite is followed by an actual fresh score.
        staged = json.loads((out / "work/finish_reviewer/observed_delivery.json").read_text())
        assert staged["generation_request"]["phase"] == "delivery"
        assert staged["access"] == ["EROFS", "EROFS", "EROFS"]
        assert not staged["private_truth_visible"]
        reviewer_home = out / "agents/worker_reviewer1-reviewer/pi-home"
        assert json.loads((reviewer_home / "observed_result_stage.json").read_text()) == {
            "source_readable": True,
            "delivery_output_present": False,
            "generation_records_present": False,
            "delivery_input_present": False,
        }
        assert [e["phase"] for e in events].count("generating_delivery") == 2
    assert all(context.shared_workspace == out / "work" for context, *_ in launches if context.rpc)


@pytest.mark.parametrize("questions", [False, True], ids=["repair", "worker-questions"])
def test_cli_parallel_assumptions_real_pi_runner_and_evaluator(tmp_path, monkeypatch, questions):
    calls = 10 if questions else 8
    result, out, events, _, launches, released, _ = prepare(
        tmp_path,
        monkeypatch,
        instructions="parallel batch." + (" Ask the planner." if questions else ""),
        parallel=True,
        calls=calls,
        candidates=2,
    )
    assert result["status"] == "completed" and result["model_calls"] == calls, result
    assert len(released) == 8  # Two questions reuse existing processes.
    assert [r["status"] for r in result["history"]] == ["accepted", "scored"]
    assert (out / "delivery/answer.txt").read_text().strip() == "42"
    intervals = [
        json.loads(line)
        for p in (out / "work").glob("worker_reviewer*/worker_intervals.jsonl")
        for line in p.read_text().splitlines()
    ]
    # The fake workers synchronize via files, so their millisecond timestamps can tie.
    order = {
        (event["type"], event["experiment"]): i
        for i, event in enumerate(events)
        if event.get("attempt") == 0
        and event["type"] in {"worker_start", "worker_end", "review_start"}
    }
    assert max(order["worker_start", n] for n in (1, 2)) < min(
        order["worker_end", n] for n in (1, 2)
    )
    cpu_sets = {}
    for context, _, cpus in launches:
        if context.rpc and context.instance_id.startswith("worker_"):
            cpu_sets.setdefault(context.workspace.name, cpus)
        if not context.rpc:
            assert set(json.loads((context.workspace / "observed_cpus.json").read_text())) == cpus
    assert cpu_sets["worker_reviewer1"].isdisjoint(cpu_sets["worker_reviewer2"])
    if not questions:
        assert order["worker_end", 2] < order["review_start", 1]
        assert len(intervals) == 3
        assert result["history"][0]["attempt"] == 1
        return
    traces = [
        json.loads(line)
        for p in (out / "work").rglob("question_trace.jsonl")
        for line in p.read_text().splitlines()
    ]
    starts = sorted(
        [t for t in traces if t["stage"] == "planner_answer_start"], key=lambda t: t["at"]
    )
    assert len(starts) == 2
    for start in starts:
        q = next(
            t for t in traces if t["stage"] == "question" and t["question"] == start["question"]
        )
        sequence = {t["stage"]: t for t in traces if t.get("call_id") == q["call_id"]}
        assert sequence["tool_execution_end"]["at"] >= sequence["answer_handled"]["at"] + 300
        assert sequence["worker_continued"]["answer"] == sequence["tool_execution_end"]["answer"]
        number = start["experiment"]
        assert not (out / f"work/worker_reviewer{number}/question.md").exists()
        assert not (out / f"work/planner/worker{number}_reply.md").exists()
    first_q = next(
        t for t in traces if t["stage"] == "question" and t["question"] == starts[0]["question"]
    )
    first_end = next(
        t["at"]
        for t in traces
        if t["stage"] == "tool_execution_end" and t["call_id"] == first_q["call_id"]
    )
    first_workers = {item["number"]: item for item in intervals if item["attempt"] == 0}
    assert first_end < starts[1]["at"] < first_workers[starts[0]["experiment"]]["end"]
    assert len([e for e in events if e["phase"] == "worker_question"]) == 2
    assert len([e for e in events if e["phase"] == "worker_answer"]) == 2
    rows = request_records(out / "agents/planner/host/request.jsonl")
    assert [row["mode"] for row in rows] == ["plan", "answer_question", "answer_question", "plan"]
    assert {row["experiment"] for row in rows if row["mode"] == "answer_question"} == {1, 2}
    assert "history" not in json.dumps(rows)
    assert "task" in rows[0] and all("task" not in row for row in rows[1:])


@pytest.mark.parametrize("repair", [False, True])
def test_new_worker_starts_after_deferred_parent_review(tmp_path, monkeypatch, repair):
    result, out, events, observations, _, _, _ = prepare(
        tmp_path, monkeypatch, candidates=2, calls=10,
        instructions="Extend previous worker." + (" Repair the parent." if repair else ""),
    )
    assert result["status"] == "completed" and len(result["history"]) == 2, result
    assert [r["status"] for r in result["history"]] == ["accepted", "scored"]
    reviews = [o["request"] for o in observations if o["role"] == "experiment_reviewer"]
    assert [r["number"] for r in reviews] == [1] * (2 if repair else 1)
    assert reviews[0]["deferred"]
    assert (reviews[-1].get("incremental") is True) == repair
    assert not (out / "work/worker_reviewer2/review.json").exists()
    last_parent_review = max(
        i for i, event in enumerate(events) if event["type"] == "review_end"
    )
    child_start = next(
        i for i, event in enumerate(events)
        if event["type"] == "worker_start" and event["experiment"] == 2
    )
    assert last_parent_review < child_start
    notice = next(
        e["message"] for e in events
        if e["type"] == "host_message" and "was accepted after review." in e["message"]
    )
    assert ("Updated score 0" in notice) == repair
    request = next(o["request"] for o in observations
                   if o["role"] == "worker" and o["request"]["number"] == 2)
    expected = {"parent": 1, "parent_output_directory": "/work/worker_reviewer1/output"}
    assert {key: request[key] for key in expected} == expected
    assert {key: result["history"][1][key] for key in expected} == expected
    assert (out / "sessions/worker_reviewer1-worker/worker.jsonl").is_file()
    assert (out / "sessions/worker_reviewer2-worker/worker.jsonl").is_file()
    access = json.loads((out / "work/worker_reviewer2/parent_access.json").read_text())
    assert access == {
        "source": "/work/worker_reviewer1/output/answer.txt",
        "parent": "42\n",
        "readonly": True,
    }
    assert (
        result["selection"]["number"] == 1
    )  # Explicit choice, despite the second valid candidate.


def test_study_runs_without_task_outputs_and_can_start_a_candidate(tmp_path, monkeypatch):
    result, out, events, _, _, _, _ = prepare(
        tmp_path, monkeypatch, instructions="Study first.", candidates=2
    )
    assert result["status"] == "completed", result
    study, candidate = result["history"]
    assert study["kind"] == "study" and study["status"] == "accepted"
    assert study["conclusion"] == "refuted" and study["statement"] == "The sum is positive."
    assert "evaluation" not in study
    assert [
        e["trigger"] for e in events
        if e["type"] in {"review_start", "review_end"} and e["experiment"] == 1
    ] == ["study", "study"]
    assert candidate["parent"] == 1 and result["selection"]["number"] == 2
    assert not (out / "work/worker_reviewer1/output/answer.txt").exists()
    assert not any(e["type"] == "scoring_start" and e["experiment"] == 1 for e in events)
    assert any(
        e["type"] == "host_message" and e["role"] == "planner"
        and "Study 1 finished." in e["message"] for e in events
    )


def test_study_gets_locked_pair_evaluation_as_evidence(tmp_path, monkeypatch):
    result, out, events, observations, _, _, _ = prepare(
        tmp_path, monkeypatch, instructions="Study first. Score the study.", candidates=2,
    )
    assert result["status"] == "completed", result
    study, candidate = result["history"]
    assert study["kind"] == "study" and study["status"] == "accepted"
    evaluation = study["evaluation"]
    assert evaluation["valid"] and evaluation["score"] == 0
    assert evaluation["metrics"]["control_gain"] == 1
    assert study["reported_metrics"]["control_gain"] == 1
    pair = out / "work/worker_reviewer1"
    assert "control.txt" in study["evaluation_fingerprint"]
    assert json.loads((pair / "evaluation.json").read_text()) == evaluation
    assert any(e.get("latest") == study for e in events)
    scoring = [e for e in events if e["type"] == "scoring_end" and e["experiment"] == 1]
    original, reused = scoring
    assert original["execution"] == study["evaluation_execution"]
    assert reused["kind"] == "study" and reused["reused_from"] == original["execution"]
    assert [
        e["trigger"] for e in events if e["type"] == "review_start" and e["experiment"] == 1
    ] == ["study", "study"]
    for role in ("planner", "experiment_reviewer"):
        messages = [
            e["message"] for e in events if e["type"] == "host_message" and e["role"] == role
            and "Study 1" in e["message"] and "Locked study evaluation" in e["message"]
        ]
        assert messages
        for message in messages:
            assert all(fragment in message for fragment in (
                "Worker conclusion (written before the locked evaluation): refuted",
                "Locked study evaluation (valid).", "matched-control comparison",
                "control_gain: 1", study["evaluation_path"],
            ))
            assert "goal met" not in message and "goal not met" not in message
            assert "Candidate" not in message
    planner_study = next(
        item for o in observations if o["role"] == "planner"
        for item in o["request"].get("completed_experiments", []) if item["kind"] == "study"
    )
    assert "score" not in planner_study
    with pytest.raises(RelayError, match="Study 1 cannot be selected for delivery"):
        selected_result({"selection": 1}, None, result["history"], allow_scored=True)
    assert candidate["parent"] == 1 and result["selection"] == candidate
    finish = next(o["request"] for o in observations if o["role"] == "finish_reviewer")
    assert finish["selection"]["number"] == 2
    assert not finish["selection"]["evaluation"]["parent_metrics"]


@pytest.fixture
def readable_guard(tmp_path, monkeypatch):
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "memory.stat").write_text("anon 0\nshmem 0\n")
    monkeypatch.setattr(memguard, "memory_cgroups", lambda: [(cgroup, 10**12)])
    started = []
    start = memguard.MemoryGuard.start

    def capture(cls, **options):
        guard = start(**options)
        assert guard is not None
        started.append(guard)
        return guard

    monkeypatch.setattr(memguard.MemoryGuard, "start", classmethod(capture))
    return started


@pytest.mark.parametrize("enabled", [True, False])
def test_guard_enabled_disabled_real_sandbox_flow(tmp_path, monkeypatch, readable_guard, enabled):
    result, _, _, _, _, _, _ = prepare(tmp_path, monkeypatch, memory_guard=enabled)
    assert result["status"] == "completed" and result["delivered"]
    assert len(readable_guard) == int(enabled)
    for guard in readable_guard:
        assert guard._stop.is_set() and not guard._thread.is_alive()
        assert not guard._watches


@pytest.mark.parametrize("stage", ["generation", "scoring"])
def test_guard_killed_evaluation_repairs_and_run_continues(
    tmp_path, monkeypatch, readable_guard, stage
):
    launch = RuntimeRegistry.launch
    killed = []
    selected = False

    def interrupt(self, context):
        nonlocal selected
        is_scoring = "/inputs/evaluator/evaluate.py" in context.command
        target = not context.rpc and not selected and is_scoring == (stage == "scoring")
        if target:
            selected = True
            # Keep one synthetic execution alive long enough for a deterministic SIGKILL.
            context = dataclasses.replace(
                context,
                command=(
                    "/opt/venv/bin/python",
                    "-c",
                    "import time; time.sleep(30)",
                ),
            )
        handle = launch(self, context)
        if target:
            poll = handle.poll
            assert handle.process is not None
            root_pid = handle.process.pid

            def stop_candidate():
                guard = readable_guard[0]
                assert root_pid in guard._watches
                procs = memguard.snapshot(root=root_pid)
                victim = next(
                    (
                        p
                        for p in procs.values()
                        if p.argv[:3]
                        == ("/opt/venv/bin/python", "-c", "import time; time.sleep(30)")
                    ),
                    None,
                )
                if victim is not None and not killed:
                    os.kill(victim.pid, signal.SIGKILL)
                    killed.append(victim.pid)
                    event = {
                        "root": root_pid,
                        "pid": victim.pid,
                        "sandbox_pid": victim.nspid,
                        "command": victim.command,
                        "process_gb": 5.0,
                        "cgroup_gb": 90.0,
                        "limit_gb": 100.0,
                        "killed": True,
                        "killed_pids": [victim.pid],
                        "reason": "killed largest process",
                    }
                    guard._events.put((event, guard._watches[root_pid][1]))
                return poll()

            monkeypatch.setattr(handle, "poll", stop_candidate)
        return handle

    monkeypatch.setattr(RuntimeRegistry, "launch", interrupt)
    result, _, events, _, _, _, _ = prepare(tmp_path, monkeypatch, generated=True)
    assert len(killed) == 1
    assert result["status"] == "completed" and result["delivered"], result
    assert result["history"][0]["evaluation"]["valid"]
    evaluations = [
        event["latest"]["evaluation"]
        for event in events
        if event["type"] == "phase_snapshot" and event["phase"] == "reviewed"
    ]
    assert any(not e["valid"] and "memory protection" in e["feedback"] for e in evaluations)
    rows = [e for e in events if e["type"] == "memory_guard"]
    assert len(rows) == 1
    assert rows[0]["role"] == "evaluator" and rows[0]["experiment"] == 1
    assert rows[0]["stage"] == stage and not rows[0]["delivered"]
    assert readable_guard[0]._stop.is_set() and not readable_guard[0]._thread.is_alive()
