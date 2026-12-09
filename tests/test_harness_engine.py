"""Deterministic workflow tests; scripted actors never call a model or task scorer."""

import hashlib
import json
import shutil
import sys
import time
from collections import defaultdict, deque
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from harness_role_helpers import ScriptedRole

from researchrelay.harness import engine
from researchrelay.harness.agents import AgentError, PiAgents, ToolContext
from researchrelay.harness.engine import Harness, run_role
from researchrelay.harness.evaluator import _ExecutionFailure
from researchrelay.harness.task import Evaluation, Limits, Task
from researchrelay.runtime.state import PiState

EXAMPLE = Path(__file__).parents[1] / "tests/fixtures/sum/task.json"


class ScriptedAgents(ScriptedRole):
    available_model_calls = sys.maxsize
    provider_quota: dict = {}

    def __init__(self, answers=(42,), reviews=(), *, selection=None, proposals=()):
        self.answers = iter(answers)
        self.reviews = deque(reviews)
        self.selection = selection
        self.proposals = deque(proposals)
        self.calls = defaultdict(list)
        self.model_calls = 0
        self.closed = False

    def assumption(self):
        return nullcontext()

    def begin_worker_batch(self, count, *, rolling=False):
        assert count == 1

    def reply(self, role, request, *, inputs, materials, workspace, **_):
        self.model_calls += 1
        self.calls[role].append(
            {"request": request, "materials": materials, "workspace": workspace}
        )
        assert set(inputs) == {"numbers"}
        assert "private_inputs" not in request["task"]
        assert not {"best", "candidates", "candidate", "original", "evaluations"} & materials.keys()
        assert "best" not in request and "original_candidate" not in request
        assert all("private" not in str(path) for path in materials.values())
        assert request["workspace"] == "/work/" + workspace.name
        assert request["output_directory"] == request["workspace"] + "/output"
        assert "response_path" not in request
        assert str(workspace.parent.parent) not in json.dumps(request)
        if role == "planner":
            if self.proposals:
                response = self.proposals.popleft()
            elif request["remaining_candidates"]:
                response = {
                    "stop": False,
                    "experiments": [
                        {"instruction": "Sum the public numbers", "kind": "candidate", "parent": 0}
                    ],
                }
            else:
                eligible = [
                    item["number"] for item in request["history"]
                    if item.get("status") in {"accepted", "scored"}
                ]
                number = (
                    self.selection
                    if self.selection is not None
                    else (eligible[-1] if eligible else 0)
                )
                response = {"stop": True, "experiments": [], "selection": number}
            return response
        if role == "worker":
            assert request["current_candidate"] == request["output_directory"]
            output = workspace / "output"
            output.mkdir(exist_ok=True)
            (output / "answer.txt").write_text(str(next(self.answers)))
            return {
                "summary": "Computed public sum; saved "
                + request["output_directory"]
                + "/answer.txt"
            }
        verdict = self.reviews.popleft() if self.reviews else "approve"
        return {
            "verdict": verdict,
            **({"implementation": "as_planned"} if role == "experiment_reviewer"
               else {"goal_met": request["selection"]["evaluation"]["passed"]}),
            "feedback": "Correct the implementation" if verdict == "revise" else "Checked",
            "findings": [{"location": request.get("current_candidate"), "detail": "Full feedback"}],
        }

    def close(self):
        self.closed = True


class FakeEvaluator:
    def __init__(self, *, fail=False):
        self.fail = fail
        self.closed = False
        self.evaluated = []
        self.contents = []

    def evaluate(self, candidate, *, experiment):
        self.evaluated.append(candidate)
        if self.fail:
            raise RuntimeError("scorer unavailable")
        try:
            number = int((candidate / "answer.txt").read_text())
        except (OSError, ValueError):
            return Evaluation(False, None)
        self.contents.append(number)
        return Evaluation(
            True, -abs(number - 42), passed=number == 42,
            metrics={"absolute_error": abs(number - 42), "exact_match": number == 42},
        )

    def assess_contributions(self, request: dict, selection: dict) -> dict:
        raise AssertionError("No contribution assessment was expected")

    def deliver(self, candidate, destination, *, experiment) -> dict[str, Path]:
        destination.mkdir()
        shutil.copyfile(candidate / "answer.txt", destination / "answer.txt")
        return {}

    def close(self):
        self.closed = True


def test_worker_and_consultation_messages_use_time_at_render(tmp_path, monkeypatch):
    deadline = 600
    now = 0
    messages = {}

    class QuestioningAgents(ScriptedAgents):
        def reply(self, role, request, **kwargs):
            nonlocal now
            render = kwargs["message"]
            if role == "worker" and not request.get("repair"):
                now = 60
                messages["assignment"] = render(True, False, {}, "")
                assert kwargs["call_tool"]("ask_planner", {"question": "Use all inputs?"}) == {
                    "answer": "Yes."
                }
            elif role == "planner" and request.get("mode") == "answer_question":
                now = 120
                messages["consultation"] = render(False, False, {}, "")
                return {"answer": "Yes."}
            elif role == "worker":
                now = 240
                messages["repair"] = render(False, False, {}, "")
            return super().reply(role, request, **kwargs)

    monkeypatch.setattr(engine, "time", SimpleNamespace(monotonic=lambda: now))
    harness = Harness(
        Task.load(EXAMPLE), tmp_path / "run",
        agents=QuestioningAgents(answers=(41, 42), reviews=("revise",)),
        evaluator=FakeEvaluator(), limits=Limits(candidates=1, max_worker_retries=1),
        deadline=deadline,
    )
    assert harness.run()["status"] == "completed"
    assert "Run time left when this message was sent: 9 min." in messages["assignment"]
    assert "Run time left when this message was sent: 8 min." in messages["consultation"]
    assert "Run time left when this message was sent: 6 min." in messages["repair"]


def run(
    tmp_path,
    *,
    answers=(42,),
    reviews=(),
    task=None,
    evaluator=None,
    candidates=1,
    retries=1,
    selection=None,
    agents=None,
):
    agents = agents or ScriptedAgents(answers, reviews, selection=selection)
    evaluator = evaluator or FakeEvaluator()
    task = task or Task.load(EXAMPLE)
    root = tmp_path / "run"
    result = Harness(
        task,
        root,
        agents=agents,
        evaluator=evaluator,
        limits=Limits(candidates=candidates, max_worker_retries=retries),
        deadline=time.monotonic() + 30,
    ).run()
    return result, agents, evaluator, root


@pytest.mark.parametrize("parent", [0, 1])
def test_parent_recorded_and_passed_through_repair_and_final_review(tmp_path, parent):
    agents = ScriptedAgents(
        answers=(40, 41, 42, 42),
        reviews=("approve",) * parent + ("revise", "approve", "revise", "approve", "approve"),
        proposals=(
            {
                "stop": False,
                "experiments": [{"instruction": "First", "kind": "candidate", "parent": 0}],
            },
            {
                "stop": False,
                "experiments": [{"instruction": "Second", "kind": "candidate", "parent": parent}],
            },
            {"stop": True, "experiments": [], "selection": 2},
        ),
    )
    result, _, _, root = run(tmp_path, agents=agents, candidates=2)
    assert result["status"] == "completed", result
    path = "/materials/baseline" if parent == 0 else "/work/worker_reviewer1/output"
    expected = {"parent": parent, "parent_output_directory": path}
    for record in [result["history"][1], result["selection"]]:
        assert {key: record[key] for key in expected} == expected
    for role in ("worker", "experiment_reviewer"):
        requests = [c["request"] for c in agents.calls[role] if c["request"]["number"] == 2]
        assert len(requests) == 3  # Initial work, ordinary repair, final-review repair.
        for request in requests:
            assert {key: request[key] for key in expected} == expected
    for call in agents.calls["finish_reviewer"]:
        selection = call["request"]["selection"]
        assert {key: selection[key] for key in expected} == expected
    planner = agents.calls["planner"][-1]["request"]
    if parent == 1:
        evaluation = planner["history"][1]["evaluation"]
        assert evaluation["parent"] == 1
        assert evaluation["parent_metrics"] == {"absolute_error": 2, "exact_match": False}
    for record in [planner["history"][1], planner["completed_experiments"][0]]:
        assert {key: record[key] for key in expected} == expected
    for filename in ("state.json", "result.json"):
        saved = json.loads((root / filename).read_text())
        assert {key: saved["history"][1][key] for key in expected} == expected
    reviewed = [
        e for e in events(root) if e.get("phase") == "reviewed" and e["latest"]["number"] == 2
    ]
    assert all(e["latest"]["parent"] == parent for e in reviewed)


def test_candidate_starts_from_accepted_study_without_parent_metrics(tmp_path):
    class StudyAgents(ScriptedAgents):
        def reply(self, role, request, **kwargs):
            result = super().reply(role, request, **kwargs)
            if role == "worker" and request["kind"] == "study":
                output = kwargs["workspace"] / "output"
                (output / "answer.txt").rename(output / "evidence.txt")
                return {
                    "summary": "Saved the result as evidence.",
                    "conclusion": "supported",
                    "statement": "The sum is positive.",
                }
            if role == "worker":
                assert request["parent"] == 1
                assert request["parent_output_directory"] == "/work/worker_reviewer1/output"
                source = kwargs["workspace"].parent.parent / request[
                    "parent_output_directory"
                ].lstrip("/")
                shutil.copyfile(source / "evidence.txt", kwargs["workspace"] / "output/answer.txt")
            return result

    agents = StudyAgents(answers=(42, 0), proposals=[
        {"stop": False, "experiments": [{
            "kind": "study", "parent": 0, "instruction": "Compute the sum",
            "question": "Is the sum positive?",
        }]},
        {"stop": False, "experiments": [
            {"kind": "candidate", "parent": 1, "instruction": "Use the study's output"}
        ]},
        {"stop": True, "experiments": [], "selection": 2},
    ])
    result, _, evaluator, root = run(tmp_path, agents=agents, candidates=2)
    assert result["status"] == "completed", result
    assert result["history"][0]["status"] == "accepted"
    assert evaluator.evaluated == [root / "work/worker_reviewer2/output"]
    assert evaluator.contents == [42]
    evaluation = agents.calls["planner"][-1]["request"]["history"][1]["evaluation"]
    assert evaluation["reported_metrics"] == {"absolute_error": 0, "exact_match": True}
    assert evaluation["parent_metrics"] == {}


def events(root):
    return [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("implementation", ["as_planned", "deviated", "incomplete", "error"])
def test_implementation_recorded_on_deferred_review(tmp_path, implementation):
    class Reviewer(ScriptedAgents):
        def reply(self, role, request, **kwargs):
            result = super().reply(role, request, **kwargs)
            if role == "experiment_reviewer":
                result["implementation"] = implementation
            return result

    result, agents, _, root = run(tmp_path, agents=Reviewer(answers=(42, 42), proposals=[
        {"stop": False, "experiments": [{"kind": "candidate", "parent": 0, "instruction": "A"}]},
        {"stop": False, "experiments": [{"kind": "candidate", "parent": 1, "instruction": "B"}]},
        {"stop": True, "experiments": [], "selection": 1},
    ]), candidates=2)
    assert result["status"] == "completed"
    # The reviewer decides acceptance independently of implementation status.
    assert result["history"][0]["status"] == "accepted"
    assert result["history"][0]["review"]["implementation"] == implementation
    for filename in ("state.json", "result.json"):
        saved = json.loads((root / filename).read_text())
        assert saved["history"][0]["review"]["implementation"] == implementation
    assert (
        json.loads((root / "work/worker_reviewer1/review.json").read_text())["implementation"]
        == implementation
    )
    review_start, review_end = (
        event for event in events(root) if event["type"] in {"review_start", "review_end"}
    )
    assert review_start["trigger"] == review_end["trigger"] == "parent"
    assert review_end["implementation"] == implementation
    notice = agents.calls["planner"][-1]["request"]["review_updates"][0]
    assert notice["number"] == 1 and notice["status"] == "accepted"
    assert (
        agents.calls["planner"][-1]["request"]["history"][0]["review"]["implementation"]
        == implementation
    )



@pytest.mark.parametrize("implementation", ["missing", "unknown", None, []])
def test_engine_supplies_implementation_validation_to_custom_agents(tmp_path, implementation):
    class Reviewer(ScriptedAgents):
        def reply(self, role, request, **kwargs):
            result = super().reply(role, request, **kwargs)
            if role == "experiment_reviewer":
                if implementation == "missing":
                    result.pop("implementation")
                else:
                    result["implementation"] = implementation
            return result

    result, _, _, _ = run(tmp_path, agents=Reviewer())
    assert result["status"] == "interrupted"
    assert "implementation" in result["error"]["message"]
    assert result["history"][0]["status"] == "under_review"


def test_complete_workflow_keeps_candidate_in_shared_workspace(tmp_path):
    result, agents, evaluator, root = run(tmp_path)
    assert result["status"] == "completed"
    assert result["goal_met"] and result["shutdown_confirmed"]
    pair = root / "work/worker_reviewer1"
    candidate = pair / "output"
    assert (root / "delivery/answer.txt").read_text() == "42"
    assert (candidate / "answer.txt").read_text() == "42"
    assert Path(result["selection"]["candidate"]) == candidate
    assert agents.calls["worker"][0]["workspace"] == pair
    assert agents.calls["experiment_reviewer"][0]["workspace"] == pair
    assert (pair / "task.md").read_text().strip() == "Sum the public numbers"
    review = result["history"][0]["review"]
    assert json.loads((pair / "review.json").read_text()) == review
    assert review["findings"][0]["detail"] == "Full feedback"
    assert not (root / "candidates").exists() and not (root / "feedback").exists()
    assert agents.closed and evaluator.closed
    assert json.loads((root / "result.json").read_text()) == result
    assert "best" not in result
    trail = events(root)
    for event in trail:
        offset = datetime.fromisoformat(event["timestamp"]).utcoffset()
        assert offset is not None and offset.total_seconds() == 0
    kinds = {e["type"] for e in trail}
    assert {
        "phase_snapshot",
        "planning_start",
        "planning_end",
        "experiment_dispatch",
        "worker_start",
        "worker_submit",
        "worker_end",
        "review_start",
        "review_end",
        "final_review_start",
        "final_review_end",
        "delivery_start",
        "delivery_end",
        "assumption_start",
        "assumption_end",
    } <= kinds
    assert next(e for e in trail if e["type"] == "planning_end")["experiments"] == [1]
    review_start, review_end = (
        event for event in trail if event["type"] in {"review_start", "review_end"}
    )
    assert review_start["trigger"] == review_end["trigger"] == "selection"
    assert review_end["verdict"] == "approve"
    phases = [item["phase"] for item in trail]
    assert phases.index("finish_reviewer") < phases.index("delivered")
    assert phases[-1] == "closed"


@pytest.mark.parametrize("suffix", ["", "\ud83d"])
def test_worker_question_is_recorded_and_returns_through_tool(tmp_path, suffix):
    question = "Should every public number be included?"
    answer = "Include every public number."
    written = "?" if suffix else ""

    class QuestioningAgents(ScriptedAgents):
        def reply(self, role, request, **kwargs):
            if role == "planner" and request.get("mode") == "answer_question":
                self.model_calls += 1
                self.calls[role].append({"request": request, **kwargs})
                assert request["experiment"] == 1
                assert request["instruction"] == "Sum the public numbers"
                assert request["parent"] == 0
                assert request["parent_output_directory"] == "/materials/baseline"
                assert request["question"] == question + suffix
                return {"answer": answer + suffix}
            if role == "worker" and not self.calls["worker"]:
                assert kwargs["call_tool"]("ask_planner", {"question": question + suffix}) == {
                    "answer": answer + suffix
                }
            return super().reply(role, request, **kwargs)

    result, agents, evaluator, root = run(
        tmp_path, agents=QuestioningAgents(answers=(41, 42)), candidates=2
    )
    assert result["status"] == "completed" and result["goal_met"]
    planning, answering, replanning, selecting = agents.calls["planner"]
    assert len({call["workspace"] for call in agents.calls["planner"]}) == 1
    assert planning["materials"] == answering["materials"] == replanning["materials"]
    assert [
        call["request"]["remaining_candidates"] for call in (planning, replanning, selecting)
    ] == [2, 1, 0]
    completed = replanning["request"]["completed_experiments"]
    assert len(completed) == 1
    assert completed[0] == {
        "number": 1,
        "kind": "candidate",
        "parent": 0,
        "parent_output_directory": "/materials/baseline",
        "evaluation_path": "/work/worker_reviewer1/evaluation.json",
        "score": result["history"][0]["evaluation"]["score"],
        "status": "scored",
    }
    assert [item["number"] for item in result["history"]] == [1, 2]
    assert len(evaluator.evaluated) == 2 and result["model_calls"] == 8
    assert [
        {k: item[k] for k in ("phase", "experiment", "question")}
        for item in events(root)
        if item["phase"] == "worker_question"
    ] == [{"phase": "worker_question", "experiment": 1, "question": question + written}]
    assert [
        {k: item[k] for k in ("phase", "experiment", "answer")}
        for item in events(root)
        if item["phase"] == "worker_answer"
    ] == [{"phase": "worker_answer", "experiment": 1, "answer": answer + written}]


@pytest.mark.parametrize("responds_after_reminder", [True, False])
def test_text_only_turn_gets_one_reminder(tmp_path, monkeypatch, responds_after_reminder):
    deadline = time.monotonic() + 30
    runner = PiAgents(
        tmp_path / "agents", config={}, runtime_env=tmp_path, node_modules=tmp_path,
        cpus=1, deadline=deadline, max_model_calls=2,
    )
    workspace = tmp_path / "work/worker_reviewer1"
    private = runner.root / "worker_reviewer1-worker"
    host = private / "host"
    host.mkdir(parents=True)
    (host / "prompt.md").write_text("Worker guidance")
    session = SimpleNamespace(
        host=host, private=private, fresh=True, interrupted=False, worker_resources="",
        handle=SimpleNamespace(context=SimpleNamespace(instance_id="worker_1"), state=PiState()),
        gpu_notices_pending=set(),
        provider=None,
        provider_run=SimpleNamespace(restart_note=lambda _: None, after_prompt=lambda *_: None),
    )
    messages = []

    def command(current, prompt, _deadline, *, settle):
        assert current is session and settle
        messages.append(prompt["message"])
        # The first turn settles without calling any tool.
        if len(messages) == 2 and responds_after_reminder:
            with ExitStack() as after_reply:
                context = ToolContext("worker", workspace, tmp_path, private.name, (), 1,
                                      deadline, after_reply)
                session.tools["respond"](context, {"response": {"summary": "Done"}})

    monkeypatch.setattr(runner, "_launch", lambda *_args, **_kwargs: session)
    monkeypatch.setattr(runner, "_prepare_session", lambda *_: None)
    monkeypatch.setattr(runner, "_shutdown", lambda _: None)
    monkeypatch.setattr(runner, "_command", command)
    with (nullcontext() if responds_after_reminder else pytest.raises(AgentError)):
        assert run_role(
            runner, "worker", {"number": 1, "instruction": "Sum the numbers"}, inputs={},
            materials={}, workspace=workspace, deadline=deadline, experiment=1,
        ) == {"summary": "Done"}
    first, reminder = messages
    assert "Sum the numbers" in first
    assert "Submit it with the respond tool." in reminder
    assert (workspace / "worker-response.json").exists() == responds_after_reminder


def test_planner_explicitly_selects_lower_scoring_candidate_after_zero_remaining_turn(tmp_path):
    result, agents, _, root = run(tmp_path, answers=(42, 39), candidates=2, selection=2)
    assert result["status"] == "completed" and not result["goal_met"]
    assert result["selection"]["number"] == 2 and result["selection"]["evaluation"]["score"] == -3
    assert (root / "delivery/answer.txt").read_text() == "39"
    assert [call["request"]["remaining_candidates"] for call in agents.calls["planner"]] == [
        2,
        1,
        0,
    ]
    for call in agents.calls["planner"]:
        assert "max_workers" not in call["request"]
        assert call["request"]["experiment_limit"] == 2
    planner = agents.calls["planner"][-1]
    assert [item["candidate"] for item in planner["request"]["history"]] == [
        "/work/worker_reviewer1/output",
        "/work/worker_reviewer2/output",
    ]
    final = agents.calls["finish_reviewer"][0]
    assert final["request"]["selection"]["candidate"] == "/work/worker_reviewer2/output"
    assert "execution" not in final["request"]["selection"]
    assert final["materials"] == {"delivery": root / "deliveries/0"}
    assert all(call["materials"] == {} for call in agents.calls["worker"])


def test_supplied_baseline_is_explicitly_selected_even_with_better_experiment(tmp_path):
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "answer.txt").write_text("41")
    task = replace(Task.load(EXAMPLE), baseline=baseline)
    result, agents, evaluator, root = run(tmp_path, task=task, selection=0)
    assert result["selection"]["number"] == 0
    assert result["baseline"]["candidate"] == str(baseline)
    assert (root / "delivery/answer.txt").read_text() == "41"
    assert len(evaluator.evaluated) == 2
    assert agents.calls["planner"][0]["request"]["baseline"]["candidate"] == "/materials/baseline"
    assert agents.calls["planner"][0]["materials"] == {"baseline": baseline}
    assert (
        agents.calls["finish_reviewer"][0]["request"]["selection"]["candidate"]
        == "/materials/baseline"
    )
    evaluation = json.loads((root / "work/baseline-evaluation.json").read_text())
    assert evaluation == result["baseline"]["evaluation"]


@pytest.mark.parametrize("selection", [None, -1, True, 1.0, "1", 0, 2])
def test_stop_requires_existing_accepted_integer_selection(tmp_path, selection):
    stop = {"stop": True, "experiments": []}
    if selection is not None:
        stop["selection"] = selection
    agents = ScriptedAgents(
        proposals=[
            {
                "stop": False,
                "experiments": [{"instruction": "Sum", "kind": "candidate", "parent": 0}],
            },
            stop,
        ]
    )
    result, _, _, root = run(tmp_path, agents=agents)
    assert result["status"] == "interrupted"
    assert "select" in result["error"]["message"].lower()
    assert result["selection"] is None and not (root / "delivery").exists()


def test_stop_cannot_select_rejected_latest_result(tmp_path):
    result, agents, _, root = run(tmp_path, reviews=("revise",), retries=0, selection=1)
    assert result["status"] == "interrupted"
    assert result["history"][0]["status"] == "not_accepted"
    assert "not deliverable" in result["error"]["message"]
    notice = agents.calls["planner"][-1]["request"]["review_updates"][0]
    assert notice["selection"] and notice["status"] == "not_accepted"
    assert not (root / "delivery").exists()


def test_children_dropped_if_parent_cannot_be_accepted(tmp_path):
    agents = ScriptedAgents(answers=(41, 42), reviews=("revise",), proposals=[
        {"stop": False, "experiments": [
            {"kind": "candidate", "parent": 0, "instruction": "Parent"},
            {"kind": "candidate", "parent": 0, "instruction": "Alternative"},
        ]},
        {"stop": False, "experiments": [
            {"kind": "candidate", "parent": 1, "instruction": "First child"},
            {"kind": "candidate", "parent": 1, "instruction": "Second child"},
        ]},
        {"stop": True, "experiments": [], "selection": 2},
    ])
    result, agents, evaluator, _ = run(tmp_path, agents=agents, candidates=4, retries=0)
    assert result["status"] == "completed", result
    assert result["admitted"] == 4 and len(evaluator.evaluated) == 2
    assert len(agents.calls["worker"]) == 2 and len(agents.calls["experiment_reviewer"]) == 2
    assert [item["status"] for item in result["history"]] == [
        "not_accepted", "accepted", "not_accepted", "not_accepted",
    ]
    notice = agents.calls["planner"][-1]["request"]
    assert [item["blocked_by"] for item in notice["completed_experiments"]] == [1, 1]
    assert notice["review_updates"][0]["status"] == "not_accepted"


def test_deferred_review_refuses_changed_scored_files(tmp_path):
    class ChangesScoredFiles(ScriptedAgents):
        def reply(self, role, request, **kwargs):
            if role == "planner" and len(request["history"]) == 1 and not request["review_updates"]:
                (kwargs["workspace"].parent / "worker_reviewer1/output/answer.txt").write_text("99")
            return super().reply(role, request, **kwargs)

    agents = ChangesScoredFiles(selection=1)
    result, _, _, root = run(tmp_path, agents=agents)
    assert result["history"][0]["status"] == "not_accepted"
    assert "changed" in result["history"][0]["delivery_error"]
    assert not agents.calls["experiment_reviewer"] and not (root / "delivery").exists()


def test_result_repair_overwrites_same_output_and_persists_only_latest_history(tmp_path):
    result, agents, evaluator, root = run(tmp_path, answers=(41, 42), reviews=("revise", "approve"))
    workers = agents.calls["worker"]
    reviews = agents.calls["experiment_reviewer"]
    assert result["status"] == "completed" and result["goal_met"]
    assert Limits().max_worker_retries == 1
    assert len(workers) == len(reviews) == len(evaluator.evaluated) == 2
    assert (
        workers[0]["workspace"]
        == workers[1]["workspace"]
        == reviews[0]["workspace"]
        == reviews[1]["workspace"]
    )
    assert evaluator.evaluated[0] == evaluator.evaluated[1]
    assert evaluator.contents == [41, 42]
    assert len(result["history"]) == 1 and result["history"][0]["attempt"] == 1
    assert workers[1]["request"]["repair"]["verdict"] == "revise"
    assert workers[1]["request"]["evaluation_stale"]
    assert workers[1]["request"]["evaluation"]["score"] == -1
    assert reviews[1]["request"]["incremental"]
    assert reviews[1]["request"]["prior_findings"] == workers[1]["request"]["repair"]
    assert reviews[1]["request"]["prior_findings"]["verdict"] == "revise"
    assert reviews[0]["request"]["prior_findings"] is None
    for index in range(2):
        assert workers[index]["request"]["attempt"] == index
        assert reviews[index]["request"]["current_candidate"] == "/work/worker_reviewer1/output"
    reviewed = [item["latest"] for item in events(root) if item["phase"] == "reviewed"]
    assert [item["attempt"] for item in reviewed] == [0, 1]
    assert [item["evaluation"]["score"] for item in reviewed] == [-1, 0]
    assert (
        json.loads((workers[0]["workspace"] / "review.json").read_text())
        == result["history"][0]["review"]
    )


@pytest.mark.parametrize("retarget", [False, True], ids=["add", "retarget"])
def test_repair_rescores_when_symlink_changes(tmp_path, retarget):
    class RepairLink(ScriptedAgents):
        def reply(self, role, request, **kwargs):
            response = super().reply(role, request, **kwargs)
            if role == "worker":
                link = kwargs["workspace"] / "output/optional.txt"
                if request["attempt"] == 1:
                    link.unlink(missing_ok=True)
                    link.symlink_to("./answer.txt")
                elif retarget:
                    link.symlink_to("answer.txt")
            return response

    result, _, evaluator, root = run(
        tmp_path, agents=RepairLink((42, 42), ("revise", "approve"))
    )
    assert result["history"][0]["status"] == "accepted"
    assert evaluator.contents == [42, 42]
    before, after = [item["latest"] for item in events(root) if item["phase"] == "reviewed"]
    assert before["evaluation_fingerprint"] != after["evaluation_fingerprint"]


@pytest.mark.parametrize(
    ("changed", "documentation_files", "expected_calls"),
    [
        (("METHOD.md", "../checks/check.py", "../checks/result.json"), ("METHOD.md",), 1),
        (("nested/METHOD.md",), (), 2),
        (("nested/check.log",), (), 2),
        (("control.txt",), ("METHOD.md",), 2),
        (
            (
                "nested/cache.pyc",
                "nested/__pycache__/extra.bin",
            ),
            (),
            1,
        ),
        (("conditional_models.npz",), (), 2),
        (("conditional_model.py",), (), 2),
        (("sources.json",), ("sources.json",), 1),
        (("sources.json",), (), 2),
        (("notes/source.json",), ("notes/*.json",), 1),
    ],
)
def test_repair_reuses_only_valid_scores_with_unchanged_evaluation_files(
    tmp_path, changed, documentation_files, expected_calls
):
    class RepairFiles(ScriptedAgents):
        def reply(self, role, request, **kwargs):
            response = super().reply(role, request, **kwargs)
            if role == "worker":
                output = kwargs["workspace"] / "output"
                (output / "predict.py").write_text("# unchanged predictor\n")
                for name in changed:
                    path = output / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(f"attempt {request['attempt']}\n")
            return response

    class TrackedEvaluator(FakeEvaluator):
        def evaluate(self, candidate, *, experiment):
            evaluation = super().evaluate(candidate, experiment=experiment)
            return replace(evaluation, execution=f"execution_{len(self.evaluated)}")

    task = replace(Task.load(EXAMPLE), documentation_files=documentation_files)
    result, agents, evaluator, root = run(
        tmp_path,
        task=task,
        agents=RepairFiles((42, 42), ("revise", "approve")),
        evaluator=TrackedEvaluator(),
    )
    assert result["status"] == "completed", result
    assert len(evaluator.evaluated) == expected_calls
    reused = [
        {k: event[k] for k in ("phase", "experiment", "attempt")}
        for event in events(root)
        if event["phase"] == "evaluation_reused"
    ]
    reuse_spans = [e for e in events(root) if e["type"] == "scoring_end" and e.get("reused")]
    assert [event["reused_from"] for event in reuse_spans] == (
        ["execution_1"] if expected_calls == 1 else []
    )
    assert reused == (
        [{"phase": "evaluation_reused", "experiment": 1, "attempt": 1}]
        if expected_calls == 1
        else []
    )
    latest = result["history"][0]
    assert latest == result["selection"]
    assert latest["evaluation_execution"] == f"execution_{expected_calls}"
    assert latest["status"] == "accepted" and latest["attempt"] == 1
    assert "evaluation_stale" not in latest
    assert "evaluation_stale" not in latest["evaluation"]["metrics"]
    pair = root / "work/worker_reviewer1"
    assert json.loads((pair / "evaluation.json").read_text()) == latest["evaluation"]
    evaluation = agents.calls["experiment_reviewer"][1]["request"]["evaluation"]
    assert evaluation["score"] == latest["evaluation"]["score"]
    assert "metrics" not in evaluation
    fingerprint = latest["evaluation_fingerprint"]
    assert list(fingerprint) == sorted(fingerprint)
    assert fingerprint["predict.py"] == hashlib.sha256(b"# unchanged predictor\n").hexdigest()
    assert all(not name.startswith("../") for name in fingerprint)
    reviewed = [event["latest"] for event in events(root) if event["phase"] == "reviewed"]
    assert (reviewed[0]["evaluation_fingerprint"] == fingerprint) == (expected_calls == 1)
    if expected_calls == 1:
        assert fingerprint == {
            "answer.txt": hashlib.sha256(b"42").hexdigest(),
            "predict.py": hashlib.sha256(b"# unchanged predictor\n").hexdigest(),
        }
        assert reviewed[0]["evaluation"] == latest["evaluation"]


@pytest.mark.parametrize(
    ("name", "documentation_files", "delivery_only"),
    [
        ("report.md", (), False),
        ("predictions.log", (), False),
        ("nested/__pycache__/predictions.pyc", (), False),
        ("notes/source.json", ("notes/*.json",), False),
        ("submission.md", (), True),
    ],
)
def test_repair_rescores_changed_declared_outputs(
    tmp_path, name, documentation_files, delivery_only
):
    class ChangeOutput(ScriptedAgents):
        def reply(self, role, request, **kwargs):
            response = super().reply(role, request, **kwargs)
            if role == "worker":
                path = kwargs["workspace"] / "output" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(str(request["attempt"]))
            return response

    task = Task.load(EXAMPLE)
    task = replace(
        task,
        outputs=task.outputs if delivery_only else (*task.outputs, name),
        delivery_outputs=(name,) if delivery_only else (),
        evaluator=replace(task.evaluator, finalize=("true",)) if delivery_only else task.evaluator,
        documentation_files=documentation_files,
    )
    result, _, evaluator, _ = run(
        tmp_path, task=task, agents=ChangeOutput((42, 42), ("revise", "approve"))
    )
    assert result["status"] == "completed", result
    assert len(evaluator.evaluated) == 2
    assert result["selection"]["evaluation_fingerprint"][name] == hashlib.sha256(b"1").hexdigest()


def test_repair_does_not_reuse_invalid_evaluation(tmp_path):
    class InitiallyInvalid(FakeEvaluator):
        def evaluate(self, candidate, *, experiment):
            evaluation = super().evaluate(candidate, experiment=experiment)
            return Evaluation(False, None) if len(self.evaluated) == 1 else evaluation

    result, _, evaluator, root = run(
        tmp_path, answers=(42, 42), reviews=("revise", "approve"), evaluator=InitiallyInvalid()
    )
    assert result["status"] == "completed"
    assert len(evaluator.evaluated) == 2
    trail = events(root)
    assert not any(event["phase"] == "evaluation_reused" for event in trail)
    assert [
        event["trigger"] for event in trail if event["type"] in {"review_start", "review_end"}
    ] == ["invalid_evaluation"] * 4


def test_previous_score_invalidated_before_repair_worker_starts(tmp_path):
    class InspectRepair(ScriptedAgents):
        def reply(self, role, request, **kwargs):
            if role == "worker" and request["attempt"]:
                pair = kwargs["workspace"]
                invalid = json.loads((pair / "evaluation.json").read_text())
                assert not invalid["valid"] and invalid["score"] is None
                assert invalid["metrics"]["evaluation_stale"] is True
                assert Evaluation.parse(invalid).metrics["evaluation_stale"] is True
                state = json.loads((pair.parent.parent / "state.json").read_text())
                assert state["history"][0]["evaluation_stale"]
                assert state["history"][0]["status"] != "accepted"
                assert state["history"][0]["evaluation"] == invalid
                assert json.loads((pair / "review.json").read_text()) == request["repair"]
                assert (pair / "task.md").read_text().strip() == request["instruction"]
                assert (pair / "output/answer.txt").read_text() == "41"
            return super().reply(role, request, **kwargs)

    result, _, _, _ = run(tmp_path, agents=InspectRepair((41, 42), ("revise", "approve")))
    assert result["status"] == "completed"
    assert "evaluation_stale" not in result["history"][0]
    assert "evaluation_stale" not in result["history"][0]["evaluation"]["metrics"]


@pytest.mark.parametrize("retries", [0, 2])
def test_repeated_result_repair_stops_at_limit_and_returns_latest_to_planner(tmp_path, retries):
    attempts = retries + 1
    result, agents, evaluator, root = run(
        tmp_path,
        candidates=2,
        retries=retries,
        agents=ScriptedAgents(
            answers=tuple(range(30, 30 + attempts)) + (42,), reviews=("revise",) * attempts,
            proposals=(
                {"stop": False, "experiments": [
                    {"kind": "candidate", "parent": 0, "instruction": "First"},
                ]},
                {"stop": True, "experiments": [], "selection": 1},
                {"stop": False, "experiments": [
                    {"kind": "candidate", "parent": 0, "instruction": "Alternative"},
                ]},
                {"stop": True, "experiments": [], "selection": 2},
            ),
        ),
    )
    assert result["status"] == "completed"
    assert len(agents.calls["worker"]) == len(evaluator.evaluated) == attempts + 1
    retry = agents.calls["planner"][2]["request"]
    prior = retry["history"]
    assert len(prior) == 1 and prior[0]["repair_round"] == retries
    assert prior[0]["retries_exhausted"] and prior[0]["status"] != "accepted"
    assert prior[0]["review"]["verdict"] == "revise"
    assert prior[0]["evaluation"]["score"] == -(12 - retries)
    assert prior[0]["candidate"] == "/work/worker_reviewer1/output"
    assert not retry["completed_experiments"]
    assert retry["review_updates"][0]["status"] == "not_accepted"
    assert retry["review_updates"][0]["selection"]
    assert [item["number"] for item in result["history"]] == [1, 2]
    assert (root / "delivery/answer.txt").read_text() == "42"


def test_final_review_repairs_same_experiment_and_regenerates_once(tmp_path):
    class InspectFinalRepair(ScriptedAgents):
        def reply(self, role, request, **kwargs):
            if role == "worker" and request["repair"] is not None:
                pair = kwargs["workspace"]
                feedback = json.loads((pair / "review.json").read_text())
                assert feedback == request["repair"]
                assert feedback["verdict"] == "revise"
                assert (pair / "task.md").read_text().strip() == request["instruction"]
                state = json.loads((pair.parent.parent / "state.json").read_text())
                assert state["selection"]["evaluation_stale"]
                assert state["selection"]["status"] != "accepted"
                assert state["selection"]["evaluation"]["score"] is None
            return super().reply(role, request, **kwargs)

    class InspectDelivery(FakeEvaluator):
        def deliver(self, candidate, destination, *, experiment):
            if destination.name == "1":
                state = json.loads((destination.parent.parent / "state.json").read_text())
                assert state["phase"] == "generating_delivery"
                assert state["selection"] == state["history"][0]
                assert state["selection"]["attempt"] == 1
                assert state["selection"]["status"] == "accepted"
                assert state["selection"]["evaluation"]["score"] == 0
                assert "evaluation_stale" not in state["selection"]
            return super().deliver(candidate, destination, experiment=experiment)

    result, agents, evaluator, root = run(
        tmp_path,
        agents=InspectFinalRepair((41, 42), ("approve", "revise", "approve", "approve")),
        evaluator=InspectDelivery(),
    )
    assert result["goal_met"] and result["status"] == "completed"
    assert len(agents.calls["finish_reviewer"]) == len(evaluator.evaluated) == 2
    assert len(result["history"]) == 1 and result["history"][0]["attempt"] == 1
    assert evaluator.evaluated[0] == evaluator.evaluated[1]
    assert (
        agents.calls["finish_reviewer"][0]["workspace"]
        == agents.calls["finish_reviewer"][1]["workspace"]
    )
    assert agents.calls["finish_reviewer"][1]["request"]["prior_findings"]["verdict"] == "revise"
    assert len(agents.calls["finish_reviewer"][1]["request"]["history"]) == 1
    assert (root / "delivery/answer.txt").read_text() == "42"


def test_baseline_final_repair_seeds_worker_zero_without_changing_baseline(tmp_path):
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "answer.txt").write_text("41")
    (baseline / "undeclared.txt").write_text("Do not copy")

    class InspectBaseline(ScriptedAgents):
        def reply(self, role, request, **kwargs):
            if role == "worker":
                pair = kwargs["workspace"]
                assert request["number"] == 0
                assert request["parent"] is None and request["parent_output_directory"] is None
                assert request["current_candidate"] == "/work/worker_reviewer0/output"
                assert (pair / "output/answer.txt").read_text() == "41"
                assert not (pair / "output/undeclared.txt").exists()
                assert kwargs["materials"] == {"baseline": baseline}
                assert json.loads((pair / "review.json").read_text()) == request["repair"]
                assert request["repair"]["verdict"] == "revise"
                assert (pair / "task.md").read_text().strip() == request["instruction"]
                state = json.loads((pair.parent.parent / "state.json").read_text())
                assert state["selection"]["candidate"] == str(pair / "output")
                assert state["selection"]["evaluation_stale"]
                assert state["selection"]["status"] != "accepted"
                assert state["selection"]["evaluation"]["score"] is None
                baseline_evaluation = json.loads(
                    (pair.parent / "baseline-evaluation.json").read_text()
                )
                assert baseline_evaluation["valid"] and baseline_evaluation["score"] == -1
            if role == "finish_reviewer" and request["repair_round"] == 1:
                state = json.loads((kwargs["workspace"].parent.parent / "state.json").read_text())
                assert state["selection"] == state["history"][0]
                assert state["selection"]["candidate"].endswith("/worker_reviewer0/output")
                assert state["selection"]["status"] == "accepted"
                assert state["selection"]["evaluation"]["score"] == 0
            return super().reply(role, request, **kwargs)

    agents = InspectBaseline(reviews=("revise", "approve", "approve"), selection=0)
    result, agents, evaluator, root = run(
        tmp_path, task=replace(Task.load(EXAMPLE), baseline=baseline), agents=agents, candidates=0
    )
    assert result["status"] == "completed" and result["goal_met"]
    assert evaluator.evaluated == [baseline, root / "work/worker_reviewer0/output"]
    assert (baseline / "answer.txt").read_text() == "41"
    assert result["baseline"]["evaluation"]["score"] == -1
    assert result["selection"]["candidate"] == str(root / "work/worker_reviewer0/output")
    assert [item["number"] for item in result["history"]] == [0]
    assert (root / "delivery/answer.txt").read_text() == "42"


def test_second_final_revision_leaves_delivery_unpublished(tmp_path):
    result, agents, _, root = run(
        tmp_path, answers=(41, 42), reviews=("approve", "revise", "approve", "revise")
    )
    assert result["status"] == "incomplete" and not result["delivered"]
    assert len(agents.calls["worker"]) == 2 and not (root / "delivery").exists()


def test_failed_final_repair_never_reselects_previous_candidate(tmp_path):
    result, _, _, root = run(
        tmp_path, answers=(41, "broken"), reviews=("approve", "revise", "approve")
    )
    assert result["status"] == "incomplete" and not result["delivered"]
    assert result["selection"]["status"] != "accepted"
    assert result["selection"]["evaluation"]["score"] is None
    assert not (root / "delivery").exists()


def test_evaluator_infrastructure_failure_is_not_a_candidate_score(tmp_path):
    result, agents, evaluator, root = run(tmp_path, evaluator=FakeEvaluator(fail=True))
    assert result["status"] == "interrupted" and result["error"]["type"] == "RuntimeError"
    assert result["shutdown_confirmed"] and agents.closed and evaluator.closed
    assert not (root / "delivery").exists()


def test_submitted_experiment_starts_worker_without_design_review(tmp_path):
    result, agents, evaluator, root = run(tmp_path, answers=(41, 42), reviews=("revise", "approve"))
    assert result["status"] == "completed" and result["goal_met"]
    assert len(agents.calls["planner"]) == 2
    assert len(agents.calls["worker"]) == len(evaluator.evaluated) == 2
    assert [item["number"] for item in result["history"]] == [1]
    phases = [item["phase"] for item in events(root) if item["type"] == "phase_snapshot"]
    assert phases[:6] == [
        "starting",
        "planner",
        "admitted",
        "parallel_workers",
        "worker",
        "evaluating",
    ]
    assert "design_rejected" not in phases


def test_deadline_closes_resources_without_starting_roles(tmp_path):
    agents, evaluator = ScriptedAgents(), FakeEvaluator()
    result = Harness(
        Task.load(EXAMPLE),
        tmp_path,
        agents=agents,
        evaluator=evaluator,
        limits=Limits(),
        deadline=time.monotonic() - 1,
    ).run()
    assert result["status"] == "interrupted" and result["error"]["type"] == "TimeoutError"
    assert agents.model_calls == 0 and agents.closed and evaluator.closed
    assert any(e["type"] == "run_interrupt" for e in events(tmp_path))


def test_failed_physical_close_does_not_claim_success(tmp_path):
    evaluator = FakeEvaluator()

    def fail_close():
        raise RuntimeError("not closed")

    evaluator.close = fail_close
    result, _, _, _ = run(tmp_path, evaluator=evaluator)
    assert result["status"] == "interrupted" and not result["shutdown_confirmed"]


def test_large_evaluation_details_point_to_shared_file_and_history_keeps_all_experiments(tmp_path):
    class DetailedEvaluator(FakeEvaluator):
        def evaluate(self, candidate, *, experiment):
            return replace(
                super().evaluate(candidate, experiment=experiment),
                metrics={"headline": 7, "rows": [{"value": i} for i in range(100)]},
            )

    result, agents, _, root = run(
        tmp_path, answers=(41,) * 34, candidates=34, evaluator=DetailedEvaluator()
    )
    request = agents.calls["experiment_reviewer"][-1]["request"]
    assert "metrics" not in request["evaluation"]
    assert request["evaluation_path"] == "/work/worker_reviewer34/evaluation.json"
    assert len(result["history"][0]["evaluation"]["metrics"]["rows"]) == 100
    path = root / "work/worker_reviewer34/evaluation.json"
    assert len(json.loads(path.read_text())["metrics"]["rows"]) == 100
    history = agents.calls["finish_reviewer"][0]["request"]["history"]
    assert len(history) == 34 and [item["number"] for item in history] == list(range(1, 35))
    assert all(item["instruction"] and item["summary"] for item in history)
    assert len(agents.calls["planner"][-1]["request"]["history"]) == 34


@pytest.mark.parametrize("goal", [True, False])
def test_task_can_have_reviewed_goal_beyond_numeric_score(tmp_path, goal):
    class ReviewedGoal(ScriptedAgents):
        def reply(self, role, request, **kwargs):
            response = super().reply(role, request, **kwargs)
            if role == "finish_reviewer":
                assert len(request["history"]) == 1
                response["goal_met"] = goal
            return response

    result, _, _, _ = run(tmp_path, agents=ReviewedGoal(answers=(41,)))
    assert result["status"] == "completed" and result["goal_met"] is goal


def test_worker_execution_contract_uses_pair_output_directory(tmp_path):
    task = Task.load(EXAMPLE)
    task = replace(task, evaluator=replace(task.evaluator, generate=("/unused/generate",)))
    result, agents, _, _ = run(tmp_path, task=task)
    assert result["status"] == "completed"
    request = agents.calls["worker"][0]["request"]
    assert (
        request["task"]["execution_contract"]["output_directory"] == "/work/worker_reviewer1/output"
    )


@pytest.mark.integration
@pytest.mark.parametrize("generated", [False, True], ids=["copy", "generated"])
def test_workflow_with_real_isolated_evaluator_and_example_task(tmp_path, generated):
    from researchrelay.harness.evaluator import EvaluatorRunner

    task = Task.load(EXAMPLE)
    if generated:
        task = replace(
            task,
            evaluator=replace(
                task.evaluator,
                finalize=(
                    "/opt/venv/bin/python",
                    "-I",
                    "-c",
                    "import json, shutil, sys; from pathlib import Path; "
                    "request = json.loads(Path(sys.argv[1]).read_text()); "
                    "shutil.copyfile(Path(request['candidate']) / 'answer.txt', "
                    "Path(sys.argv[2]) / 'answer.txt'); print('generated delivery')",
                ),
                parameters={"horizon": 7},
            ),
        )
    runtime = Path(__file__).parents[1] / ".venv"
    evaluator = EvaluatorRunner(
        task,
        tmp_path / "evaluation",
        runtime_env=runtime,
        cpus=1,
        deadline=time.monotonic() + 30,
    )
    result, agents, _, root = run(tmp_path, evaluator=evaluator, task=task)
    assert result["status"] == "completed" and result["goal_met"]
    assert (root / "delivery/answer.txt").read_text() == "42"
    review = agents.calls["finish_reviewer"][0]
    expected = {
        "kind": "generated" if generated else "copy",
        "phase": "delivery",
        "candidate": "/work/worker_reviewer1/output",
        "outputs": ["answer.txt"],
        "completed": True,
    }
    if generated:
        expected["request"] = "/materials/generation_request/request.json"
        request = json.loads(
            (review["materials"]["generation_request"] / "request.json").read_text()
        )
        assert request["phase"] == "delivery" and request["parameters"]["horizon"] == 7
    else:
        assert "generation_request" not in review["materials"]
    assert "generation_logs" not in review["materials"]
    assert review["request"]["delivery_execution"] == expected


class DeliveryEvaluator(FakeEvaluator):
    def __init__(self, failures=1, *, infrastructure=False):
        super().__init__()
        self.failures = failures
        self.infrastructure = infrastructure
        self.deliveries = []

    def deliver(self, candidate, destination, *, experiment):
        self.deliveries.append(candidate)
        if len(self.deliveries) <= self.failures:
            if self.infrastructure:
                raise RuntimeError("sandbox unavailable")
            raise _ExecutionFailure(
                "PRIVATE wrapper and host paths",
                stderr=(
                    "PRIVATE diagnostics before traceback\n"
                    "Traceback (most recent call last):\n"
                    '  File "/inputs/candidate/program.py", line 7, in predict\n'
                    '    print("PRIVATE source or locals")\n'
                    "ValueError: synthetic candidate error\n"
                    "PRIVATE trailing diagnostics\n"
                ),
            )
        return super().deliver(candidate, destination, experiment=experiment)


@pytest.mark.parametrize("failures", [1, 2])
def test_delivery_execution_failure_uses_existing_final_repair(tmp_path, failures):
    result, agents, evaluator, root = run(
        tmp_path, answers=(41, 42), evaluator=DeliveryEvaluator(failures)
    )
    assert result["status"] == ("completed" if failures == 1 else "incomplete")
    assert result["delivered"] == (failures == 1)
    assert result["shutdown_confirmed"] and agents.closed and evaluator.closed
    assert "error" not in result
    assert len(evaluator.deliveries) == len(evaluator.evaluated) == 2
    assert len(agents.calls["worker"]) == len(agents.calls["experiment_reviewer"]) == 2
    assert len(agents.calls["finish_reviewer"]) == (1 if failures == 1 else 0)
    first, repair = agents.calls["worker"]
    assert first["workspace"] == repair["workspace"]
    request = repair["request"]
    assert request["number"] == 1 and request["attempt"] == 1
    assert request["evaluation_stale"]
    feedback = request["repair"]["feedback"]
    assert request["repair"]["verdict"] == "revise"
    assert "cannot access delivery inputs" in feedback
    assert "public data at a comparable scale" in feedback
    assert 'File "/inputs/candidate/program.py", line 7, in predict' in feedback
    assert "ValueError" in feedback
    assert "synthetic candidate error" not in feedback
    assert "PRIVATE" not in json.dumps(request)
    assert result["admitted"] == len(result["history"]) == 1
    assert result["selection"]["attempt"] == 1
    trail = events(root)
    failed = [e for e in trail if e["type"] == "delivery_generation_failed"]
    assert len(failed) == failures
    assert [(e["experiment"], e["attempt"], e["repair_round"]) for e in failed] == [
        (1, n, n) for n in range(failures)
    ]
    assert all(e["error_type"] == "_ExecutionFailure" for e in failed)
    assert "PRIVATE" not in json.dumps(trail)
    assert not any(e["type"] == "run_interrupt" for e in trail)
    if failures == 2:
        assert any(e["phase"] == "finish_unresolved" for e in trail)
        assert not (root / "delivery").exists()


@pytest.mark.parametrize("finalizer_fails", [False, True])
def test_selected_baseline_can_be_repaired_for_delivery(tmp_path, finalizer_fails):
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "answer.txt").write_text("41")
    evaluator = DeliveryEvaluator(failures=int(finalizer_fails))
    result, agents, _, root = run(
        tmp_path,
        task=replace(Task.load(EXAMPLE), baseline=baseline),
        answers=(42 if finalizer_fails else 41,),
        reviews=() if finalizer_fails else ("revise", "approve", "approve"),
        evaluator=evaluator,
        candidates=0,
        selection=0,
    )
    assert result["status"] == "completed", result
    assert result["baseline"]["attempt"] == 0
    assert len(agents.calls["worker"]) == 1
    repaired = root / "work/worker_reviewer0/output"
    assert evaluator.deliveries == [baseline, repaired]
    assert evaluator.evaluated == ([baseline, repaired] if finalizer_fails else [baseline])
    failures = [event for event in events(root) if event["type"] == "delivery_generation_failed"]
    assert [(event["experiment"], event["attempt"]) for event in failures] == (
        [(0, 0)] if finalizer_fails else []
    )


def test_delivery_infrastructure_failure_still_interrupts(tmp_path):
    result, agents, evaluator, root = run(
        tmp_path, evaluator=DeliveryEvaluator(infrastructure=True)
    )
    assert result["status"] == "interrupted"
    assert result["error"]["type"] == "RuntimeError"
    assert result["shutdown_confirmed"] and agents.closed and evaluator.closed
    assert len(agents.calls["worker"]) == 1
    assert not any(e["type"] == "delivery_generation_failed" for e in events(root))


@pytest.mark.parametrize("with_baseline", [False, True])
def test_review_requests_include_baseline_evaluation_only_when_present(tmp_path, with_baseline):
    task = Task.load(EXAMPLE)
    if with_baseline:
        baseline = tmp_path / "baseline"
        baseline.mkdir()
        (baseline / "answer.txt").write_text("41")
        task = replace(task, baseline=baseline)
    result, agents, _, root = run(tmp_path, task=task)
    assert result["status"] == "completed"
    for role in ("experiment_reviewer", "finish_reviewer"):
        request = agents.calls[role][0]["request"]
        if with_baseline:
            assert request["baseline_evaluation_path"] == "/work/baseline-evaluation.json"
            assert (root / "work/baseline-evaluation.json").is_file()
        else:
            assert "baseline_evaluation_path" not in request
