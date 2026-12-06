"""Event-controlled scheduler tests; native cases use fake Pi in real namespaces, no models."""

from __future__ import annotations

import json
import shutil
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import pytest
from harness_role_helpers import ScriptedRole, feed_scripted_requests

from researchrelay.common import RelayError
from researchrelay.harness import agents as agent_module
from researchrelay.harness import engine, pi_launch
from researchrelay.harness.agents import PiAgents
from researchrelay.harness.cancellation import check_cancelled, is_cancelled, wake_on_cancel
from researchrelay.harness.engine import Harness, run_role
from researchrelay.harness.evaluator import evaluation_fingerprint, verify_evaluation
from researchrelay.harness.gpu import GPUJobs
from researchrelay.harness.gpu_backends import JobStatus, LocalBackend
from researchrelay.harness.resume import load_resume
from researchrelay.harness.role_runtime import RuntimeRegistry, live_namespace_members
from researchrelay.harness.runfiles import read_jsonl
from researchrelay.harness.task import (
    RESPONSE_FIELDS,
    Evaluation,
    Evaluator,
    Limits,
    Task,
    selected_result,
    write_json,
)
from researchrelay.runtime.providers import ProviderResources

PROJECT = Path(__file__).parents[1]
RUNTIME = PROJECT / ".venv"
FIXTURE = PROJECT / "tests/fixtures/harness_parallel/fake_pi.cjs"


class Trace:
    def __init__(self):
        self.lock = threading.RLock()
        self.rows: list[tuple[str, str, int, int]] = []

    def add(self, phase: str, label: str) -> None:
        with self.lock:
            self.rows.append((phase, label, time.monotonic_ns(), threading.get_ident()))

    def when(self, phase: str, label: str) -> int:
        return next(stamp for event, name, stamp, _ in self.rows if (event, name) == (phase, label))

    def labels(self, phase: str) -> list[str]:
        return [name for event, name, _, _ in self.rows if event == phase]


class GatedAgents(ScriptedRole):
    available_model_calls = sys.maxsize
    provider_quota: dict = {}

    def __init__(self, proposals: list[dict], labels: list[str], trace: Trace, *, gated=True):
        self.proposals = deque(proposals)
        self.planner_requests: list[dict] = []
        self.trace = trace
        self.model_calls = 0
        self.started = {label: threading.Event() for label in labels}
        self.finished = {label: threading.Event() for label in labels}
        self.release = {label: threading.Event() for label in labels}
        self.review_started = {label: threading.Event() for label in labels}
        self.reviewed = {label: threading.Event() for label in labels}
        self.review_release = {label: threading.Event() for label in labels}
        for event in self.review_release.values():
            event.set()
        if not gated:
            for event in self.release.values():
                event.set()
        self.active = 0
        self.peak = 0
        self.closed = threading.Event()
        self.fail: set[str] = set()
        self.batch_sizes: list[int] = []

    def assumption(self):
        return nullcontext()

    def begin_worker_batch(self, count: int, *, rolling: bool = False) -> None:
        self.trace.add("batch", str(count))
        self.batch_sizes.append(count)

    def _work(self, label: str, request: dict, workspace: Path, deadline: float) -> dict:
        if not self.release[label].wait(max(0, min(4, deadline - time.monotonic()))):
            raise TimeoutError(f"Test gate not released: {label}")
        if label in self.fail:
            raise RuntimeError(f"worker {label} failed")
        if self.closed.is_set():
            raise RuntimeError(f"worker {label} cancelled by close")
        output = workspace / "output"
        output.mkdir(exist_ok=True)
        (output / "answer.txt").write_text(label)
        return {"summary": label}

    def reply(self, role, request, *, workspace, deadline, **_):
        with self.trace.lock:
            self.model_calls += 1
        if role == "worker" or request.get("scope") == "result":
            assert "execution" not in request
        if role == "planner":
            self.planner_requests.append(request)
            self.trace.add("planner", str(len(self.proposals)))
            response = (
                self.proposals.popleft()
                if self.proposals
                else {"stop": True, "experiments": [], "selection": 1}
            )
            return response
        if role != "worker":
            label = request.get("instruction", "finish")
            self.trace.add("review_" + request["scope"], label)
            if request["scope"] == "result":
                self.review_started[label].set()
                if not self.review_release[label].wait(4):
                    raise TimeoutError(f"Test review gate not released: {label}")
                self.trace.add("review_done", label)
                self.reviewed[label].set()
            return {
                "verdict": "approve",
                "feedback": "synthetic check",
                **({"implementation": "as_planned"} if role == "experiment_reviewer"
                   else {"goal_met": request["selection"]["evaluation"]["passed"]}),
            }
        label = request["instruction"]
        with self.trace.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.trace.add("worker_start", label)
            self.started[label].set()
        try:
            return self._work(label, request, workspace, deadline)
        finally:
            with self.trace.lock:
                self.active -= 1
                self.trace.add("worker_end", label)
                self.finished[label].set()

    def close(self) -> None:
        self.trace.add("agents_close", "all")
        self.closed.set()
        for event in (*self.release.values(), *self.review_release.values()):
            event.set()


class OrderedEvaluator:
    def __init__(
        self, trace: Trace, *, passed: set[str] | None = None, invalid: set[str] | None = None,
    ):
        self.trace = trace
        self.passed = passed or set()
        self.invalid = invalid or set()
        self.closed = False
        self.evaluated: list[str] = []

    def evaluate(self, candidate: Path, *, experiment: int) -> Evaluation:
        label = (candidate / "answer.txt").read_text()
        self.trace.add("evaluate", label)
        self.evaluated.append(label)
        if label in self.invalid:
            return Evaluation(False, None)
        return Evaluation(True, 1.0, label in self.passed)

    def deliver(
        self, candidate: Path, destination: Path, *, experiment: int,
    ) -> dict[str, Path]:
        self.trace.add("deliver", (candidate / "answer.txt").read_text())
        destination.mkdir()
        shutil.copyfile(candidate / "answer.txt", destination / "answer.txt")
        return {}

    def assess_contributions(self, request: dict, selection: dict) -> dict:
        raise AssertionError("This task does not declare contributions")

    def close(self) -> None:
        self.trace.add("evaluator_close", "all")
        self.closed = True


def proposal(*experiments: str) -> dict:
    return {
        "stop": False,
        "experiments": [
            {"instruction": label, "kind": "candidate", "parent": 0} for label in experiments
        ],
    }


def harness(
    tmp_path: Path,
    agents: GatedAgents,
    evaluator: OrderedEvaluator,
    *,
    candidates: int,
    workers: int,
    planner_mode: str = "batch",
) -> Harness:
    evaluator_directory = tmp_path / "evaluator"  # apart from the run: resume hashes its files
    evaluator_directory.mkdir(parents=True, exist_ok=True)
    task = Task(
        "parallel",
        "Synthetic scheduling",
        {},
        ("answer.txt",),
        Evaluator(evaluator_directory, ("/unused/trusted-scorer",)),
    )
    instance = Harness(
        task,
        tmp_path / "run",
        agents=agents,
        evaluator=evaluator,
        limits=Limits(
            seconds=15, candidates=candidates, max_workers=workers, planner_mode=planner_mode,
        ),
        deadline=time.monotonic() + 15,
    )
    original = instance._record

    def record(phase: str, **fields) -> None:
        with instance.lock:
            agents.trace.add("record", phase)
            original(phase, **fields)

    instance._record = record
    return instance


def controlled(instance: Harness, agents: GatedAgents, control: Callable[[], None]) -> dict:
    errors: list[BaseException] = []

    def supervise() -> None:
        try:
            control()
        except BaseException as error:
            errors.append(error)
        finally:
            for event in (*agents.release.values(), *agents.review_release.values()):
                event.set()

    supervisor = threading.Thread(target=supervise, daemon=True)
    supervisor.start()
    try:
        result = instance.run()
    finally:
        for event in (*agents.release.values(), *agents.review_release.values()):
            event.set()
        supervisor.join(timeout=5)
    assert not supervisor.is_alive(), "Test supervisor did not terminate"
    assert not errors, str(errors)
    return result


def wait(event: threading.Event) -> None:
    assert event.wait(3), "Expected worker transition did not occur"


def assert_closed(result: dict, agents: GatedAgents, evaluator: OrderedEvaluator) -> None:
    assert result["shutdown_confirmed"]
    assert agents.closed.is_set() and evaluator.closed and agents.active == 0


def test_parallel_pipeline_evaluates_and_reviews_before_peer_worker_finishes(tmp_path: Path):
    trace = Trace()
    agents = GatedAgents([proposal("A", "B")], ["A", "B"], trace)
    evaluator = OrderedEvaluator(trace, invalid={"B"})
    instance = harness(tmp_path, agents, evaluator, candidates=2, workers=2)
    main = threading.get_ident()

    def control():
        wait(agents.started["A"])
        wait(agents.started["B"])
        assert not agents.finished["A"].is_set() and not agents.finished["B"].is_set()
        assert not evaluator.evaluated
        agents.release["B"].set()
        wait(agents.reviewed["B"])
        assert evaluator.evaluated == ["B"]
        assert not agents.finished["A"].is_set()
        agents.release["A"].set()

    result = controlled(instance, agents, control)
    assert result["status"] == "completed"
    assert agents.peak == 2 and evaluator.evaluated == ["B", "A"]
    assert trace.when("review_done", "B") < trace.when("worker_end", "A")
    assert trace.when("evaluate", "A") > trace.when("worker_end", "A")
    assert all(
        thread != main
        for event, label, _, thread in trace.rows
        if event in {"worker_start", "evaluate"} or (event == "review_result" and label == "B")
    )
    assert all(
        thread == main
        for event, _, _, thread in trace.rows
        if event in {"planner", "review_finish"}
    )
    assert not trace.labels("review_design")
    assert [item["instruction"] for item in result["history"]] == ["A", "B"]
    assert all("execution" not in item for item in result["history"])
    dispatches = [
        json.loads(line)
        for line in (instance.directory / "events.jsonl").read_text().splitlines()
        if json.loads(line)["type"] == "experiment_dispatch"
    ]
    assert len(dispatches) == 2 and all("execution" not in event for event in dispatches)
    assert result["selection"]["instruction"] == "A"
    assert agents.batch_sizes and agents.batch_sizes[-1] == 1
    assert json.loads((instance.directory / "result.json").read_text()) == result
    phases = [
        event["phase"]
        for line in (instance.directory / "events.jsonl").read_text().splitlines()
        if (event := json.loads(line))["type"] == "phase_snapshot"
    ]
    assert phases == trace.labels("record")
    assert_closed(result, agents, evaluator)


def test_single_submission_per_turn_waits_for_batch_results(tmp_path: Path):
    trace = Trace()
    agents = GatedAgents([proposal(label) for label in "ABC"], list("ABC"), trace)
    evaluator = OrderedEvaluator(trace)
    instance = harness(tmp_path, agents, evaluator, candidates=3, workers=3)

    def control():
        for index, label in enumerate("ABC"):
            wait(agents.started[label])
            for later in "ABC"[index + 1 :]:
                assert not agents.started[later].wait(0.03)
            agents.release[label].set()
            wait(agents.finished[label])

    result = controlled(instance, agents, control)
    assert agents.peak == 1 and evaluator.evaluated == list("ABC")
    for left, right in zip("AB", "BC", strict=True):
        assert trace.when("worker_start", right) > trace.when("evaluate", left)
    assert len(agents.planner_requests) == 4
    assert agents.planner_requests[-1]["remaining_candidates"] == 0
    for index, request in enumerate(agents.planner_requests):
        assert [item["instruction"] for item in request["history"]] == list("ABC"[:index])
        if index:
            latest = request["history"][-1]
            assert latest["status"] == "scored" and "review" not in latest
            assert latest["evaluation"]["score"] == 1.0
            assert trace.when("planner", str(3 - index)) > trace.when(
                "evaluate", "ABC"[index - 1]
            )
    assert_closed(result, agents, evaluator)


def test_old_execution_fields_are_ignored_and_whole_batch_finishes_before_replanning(
    tmp_path: Path,
):
    trace = Trace()
    legacy = proposal(*"ABCDE")
    for item, mode in zip(
        legacy["experiments"], ["parallel", "parallel", "serial", "serial", "parallel"], strict=True
    ):
        item["execution"] = mode
    agents = GatedAgents([legacy], list("ABCDE"), trace)
    evaluator = OrderedEvaluator(trace)
    instance = harness(tmp_path, agents, evaluator, candidates=6, workers=2)

    def control():
        wait(agents.started["A"])
        wait(agents.started["B"])
        agents.release["A"].set()
        wait(agents.started["C"])
        assert not agents.finished["B"].is_set()
        agents.release["C"].set()
        wait(agents.started["D"])
        assert not agents.finished["B"].is_set()
        agents.release["D"].set()
        wait(agents.started["E"])
        agents.release["E"].set()
        wait(agents.finished["E"])
        assert len(agents.planner_requests) == 1
        agents.release["B"].set()

    result = controlled(instance, agents, control)
    assert sorted(evaluator.evaluated) == list("ABCDE") and agents.peak == 2
    assert trace.when("worker_start", "C") < trace.when("worker_end", "B")
    planner_rows = [stamp for event, _, stamp, _ in trace.rows if event == "planner"]
    assert len(planner_rows) == 2 and planner_rows[1] > max(
        trace.when("evaluate", label) for label in "ABCDE"
    )
    assert all("execution" not in item for item in result["history"])
    assert_closed(result, agents, evaluator)


def test_parallel_limit_keeps_slot_until_review_then_refills_without_waiting_for_peer(
    tmp_path: Path,
):
    trace = Trace()
    agents = GatedAgents([proposal(*"ABCD")], list("ABCD"), trace)
    evaluator = OrderedEvaluator(trace, invalid={"B"})
    instance = harness(tmp_path, agents, evaluator, candidates=4, workers=2)
    agents.review_release["B"].clear()

    def control():
        wait(agents.started["A"])
        wait(agents.started["B"])
        assert not agents.started["C"].is_set() and not agents.started["D"].is_set()
        agents.release["B"].set()
        wait(agents.review_started["B"])
        assert agents.finished["B"].is_set() and evaluator.evaluated == ["B"]
        assert not agents.started["C"].wait(0.03) and not agents.started["D"].is_set()
        agents.review_release["B"].set()
        wait(agents.started["C"])
        assert trace.when("worker_start", "C") > trace.when("review_done", "B")
        assert not agents.started["D"].is_set() and not agents.finished["A"].is_set()
        agents.release["C"].set()
        wait(agents.started["D"])
        assert not agents.finished["A"].is_set()
        agents.release["A"].set()
        agents.release["D"].set()

    result = controlled(instance, agents, control)
    assert agents.peak == 2 and sorted(evaluator.evaluated) == list("ABCD")
    assert [item["instruction"] for item in result["history"]] == list("ABCD")
    assert_closed(result, agents, evaluator)


@pytest.mark.parametrize(
    "after_first_batch", [False, True], ids=["total-budget", "remaining-budget"]
)
def test_candidate_budget_rejects_whole_batch_without_truncating(
    tmp_path: Path, after_first_batch: bool
):
    trace = Trace()
    proposals = [proposal("A"), proposal("B", "C")] if after_first_batch else [proposal(*"ABC")]
    agents = GatedAgents(proposals, list("ABC"), trace, gated=False)
    evaluator = OrderedEvaluator(trace)
    instance = harness(tmp_path, agents, evaluator, candidates=2, workers=2)
    result = instance.run()
    assert result["status"] == "interrupted"
    expected = ["A"] if after_first_batch else []
    assert trace.labels("worker_start") == expected and evaluator.evaluated == expected
    assert not (instance.directory / "delivery").exists()
    assert (
        "budget" in result["error"]["message"].lower()
        or "remaining" in result["error"]["message"].lower()
    )
    assert_closed(result, agents, evaluator)


@pytest.mark.parametrize("plain_text", [False, True])
def test_rolling_planning_notifies_refills_waits_and_defers_stop(tmp_path: Path, plain_text):
    calls = [threading.Event() for _ in range(5)]
    return_empty = threading.Event()
    recorded = {label: threading.Event() for label in "ABCDEF"}
    receipts = []

    class RollingAgents(GatedAgents):
        def act(self, role, request, *, tools, **kwargs):
            def respond(context, arguments):
                if plain_text and role == "planner" and len(self.planner_requests) == 3:
                    assert kwargs["follow_up"]("Waiting for the remaining results.") is None
                    return None
                receipt = tools["respond"](context, arguments)
                if role == "planner":
                    receipts.append(receipt)
                return receipt

            return super().act(role, request, tools={**tools, "respond": respond}, **kwargs)

        def reply(self, role, request, **kwargs):
            response = super().reply(role, request, **kwargs)
            if role == "planner":
                index = len(self.planner_requests) - 1
                calls[index].set()
                if index == 2:
                    wait(return_empty)
            return response

    trace = Trace()
    agents = RollingAgents(
        [
            proposal(*"ABC"),
            proposal(*"DEF"),
            proposal(),
            {"stop": True, "experiments": [], "selection": 1},
            {"stop": True, "experiments": [], "selection": 4},
        ],
        list("ABCDEF"),
        trace,
    )
    class RejectB(OrderedEvaluator):
        def evaluate(self, candidate: Path, *, experiment: int) -> Evaluation:
            evaluation = super().evaluate(candidate, experiment=experiment)
            if (candidate / "answer.txt").read_text() == "B":
                return Evaluation(False, None, False)
            return evaluation

    evaluator = RejectB(trace)
    instance = harness(tmp_path, agents, evaluator, candidates=6, workers=3, planner_mode="rolling")
    original = instance._record

    def record(phase: str, **fields) -> None:
        original(phase, **fields)
        if phase in {"scored", "reviewed"}:
            recorded[fields["latest"]["instruction"]].set()

    instance._record = record

    def control():
        for label in "ABC":
            wait(agents.started[label])
        agents.release["B"].set()
        wait(calls[1])
        wait(agents.started["D"])
        assert not agents.finished["A"].is_set() and not agents.finished["C"].is_set()
        agents.release["A"].set()
        wait(calls[2])
        wait(agents.started["E"])
        for label in "CD":
            agents.release[label].set()
            wait(recorded[label])
        wait(agents.started["F"])
        assert len(agents.planner_requests) == 3
        return_empty.set()
        wait(calls[3])
        agents.release["E"].set()
        wait(recorded["E"])
        agents.release["F"].set()
        wait(calls[4])

    result = controlled(instance, agents, control)
    assert result["status"] == "completed", result.get("error")
    assert result["selection"]["number"] == 4
    assert result["planner_notified_experiments"] == [1, 2, 3, 4, 5, 6]
    requests = agents.planner_requests
    assert [[e["number"] for e in r["completed_experiments"]] for r in requests] == [
        [], [2], [1], [3, 4], [5, 6]
    ]
    assert requests[1]["running_experiments"] == [
        {"number": 1, "instruction": "A", "kind": "candidate", "parent": 0},
        {"number": 3, "instruction": "C", "kind": "candidate", "parent": 0},
    ]
    assert requests[1]["queued_experiments"] == []
    assert {e["number"] for e in requests[2]["queued_experiments"]} >= {6}
    assert requests[1]["free_worker_slots"] == 1
    assert [r["remaining_candidates"] for r in requests] == [6, 3, 0, 0, 0]
    assert 0 < requests[1]["remaining_wall_seconds"] < 15
    assert requests[1]["remaining_model_calls"] == 195  # 1 planner, 3 workers, 1 review.
    assert requests[1]["completed_experiments"][0]["status"] == "not_accepted"
    assert requests[-1]["free_worker_slots"] == 3
    assert [r["planner_deferred_stop"] for r in requests] == [False] * 4 + [True]
    assert receipts[-2] == {
        "accepted": True,
        "message": "Recorded Experiment 1 as your provisional selection. "
        "Still running: Experiment 5, Experiment 6. "
        "The host stops waiting when all admitted experiments finish or when 10% of the run time "
        "remains, whichever comes first. If they finish first, make your final decision then. "
        "Otherwise, the host cancels the remaining experiments and proceeds with this selection.",
    }
    assert receipts[-1] == {"accepted": True}
    assert not any(e["status"] == "cancelled" for e in result["history"])
    (waited,) = [
        event
        for _, event in read_jsonl(instance.directory / "events.jsonl")
        if event["type"] == "planning_end" and event.get("wait")
    ]
    assert waited["experiments"] == []
    assert waited.get("text") == ("Waiting for the remaining results." if plain_text else None)
    assert agents.peak == 3


def test_rolling_wakes_planner_once_at_deadline_threshold(tmp_path: Path, monkeypatch):
    trace = Trace()
    agents = GatedAgents([proposal("A", "B"), proposal()], ["A", "B"], trace)
    instance = harness(
        tmp_path, agents, OrderedEvaluator(trace), candidates=2, workers=1, planner_mode="rolling",
    )
    now = instance.deadline - 15
    timeouts = []
    notices = []

    def wait_for_work(futures, *, timeout, return_when):
        nonlocal now
        timeouts.append(timeout)
        if len(timeouts) == 1:
            wait(agents.started["A"])
            now += timeout
            return wait_futures(futures, timeout=0, return_when=return_when)
        for release in agents.release.values():
            release.set()
        return wait_futures(futures, timeout=3, return_when=return_when)

    planning = agents.reply

    def reply(role, request, *, message, **kwargs):
        if role == "planner" and request.get("deadline_notice"):
            assert request["free_worker_slots"] == 0
            assert [item["number"] for item in request["running_experiments"]] == [1]
            assert [item["number"] for item in request["queued_experiments"]] == [2]
            assert not request["completed_experiments"]
            notices.append(message(False, False, {}, ""))
        return planning(role, request, **kwargs)

    monkeypatch.setattr(engine, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(engine, "wait", wait_for_work)
    monkeypatch.setattr(agents, "reply", reply)
    assert instance.run()["status"] == "completed"
    assert timeouts[:2] == [13.5, 1.5]
    assert len(notices) == 1
    assert (
        "Time left: 0 min. The run ends when the time is up; without a selected candidate "
        "that has passed finish review nothing is delivered."
    ) in notices[0]


def test_rolling_without_stop_still_interrupts_on_budget_exhaustion(tmp_path, monkeypatch):
    trace = Trace()
    agents = GatedAgents([proposal("A"), proposal()], ["A"], trace)
    instance = harness(
        tmp_path, agents, OrderedEvaluator(trace), candidates=1, workers=1, planner_mode="rolling",
    )
    now = instance.deadline - 15

    def advance_clock(futures, *, timeout, return_when):
        nonlocal now
        wait(agents.started["A"])
        now += timeout
        return wait_futures(futures, timeout=0, return_when=return_when)

    monkeypatch.setattr(engine, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(engine, "wait", advance_clock)
    result = instance.run()
    assert result["status"] == "interrupted" and not result["delivered"]
    assert result["error"] == {"type": "TimeoutError", "message": "Run time budget exhausted"}
    assert result["requested_selection"] is None
    assert not (instance.directory / "delivery").exists()
    assert not any(
        e["type"] == "experiment_cancelled"
        for _, e in read_jsonl(instance.directory / "events.jsonl")
    )


def wait_for_cancellation() -> None:
    condition = threading.Condition()
    with wake_on_cancel(condition), condition:
        assert condition.wait_for(is_cancelled, timeout=3)
    check_cancelled()


@pytest.mark.parametrize("stage", ["queued", "reviewing", "reviewing-io-error", "repairing"])
def test_cutoff_preserves_scored_parent_when_review_is_cancelled(tmp_path, monkeypatch, stage):
    trace = Trace()
    entered = threading.Event()

    class ParentAgents(GatedAgents):
        def reply(self, role, request, **kwargs):
            if role == "experiment_reviewer":
                if stage == "repairing":
                    return {
                        "verdict": "revise", "feedback": "Repair the output",
                        "implementation": "deviated",
                    }
                (kwargs["workspace"] / "review.json").write_text("partial review")
                entered.set()
                wait_for_cancellation()
            return super().reply(role, request, **kwargs)

        def _work(self, label, request, workspace, deadline):
            assert request["repair_round"] == 1
            (workspace / "output/answer.txt").write_text("unfinished repair")
            entered.set()
            wait_for_cancellation()
            raise AssertionError("Repair should have been cancelled")

    agents = ParentAgents([], ["A"], trace)
    instance = harness(
        tmp_path, agents, OrderedEvaluator(trace), candidates=2, workers=1, planner_mode="rolling",
    )
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "answer.txt").write_text("baseline")
    instance.task = replace(instance.task, baseline=baseline)
    workspace = instance.directory / "work/worker_reviewer1"
    output = workspace / "output"
    review_path = workspace / "review.json"
    evaluation = Evaluation(True, 1.0).to_dict()
    research = instance._research

    if stage == "reviewing-io-error":
        unlink = Path.unlink

        def fail_to_remove_review(path, *args, **kwargs):
            if path == review_path:
                raise OSError("Could not remove the partial review")
            return unlink(path, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", fail_to_remove_review)

    def research_at_cutoff():
        output.mkdir(parents=True)
        (output / "answer.txt").write_text("A")
        write_json(workspace / "evaluation.json", evaluation)
        original = {
            "number": 1, "kind": "candidate", "parent": 0, "status": "scored",
            "instruction": "A", "repair_round": 0, "candidate": str(output),
            "evaluation": evaluation, "evaluation_fingerprint": evaluation_fingerprint(
                instance.task, output,
            ),
        }
        instance.history = [original]
        instance.pending = [{"number": 2, "kind": "candidate", "parent": 1, "instruction": "B"}]
        instance.requested_selection = 0
        instance.deferred_stop = True
        directories = {path for path in instance.directory.rglob("*") if path.is_dir()}
        hold_slot = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                if stage == "queued":
                    pool.submit(hold_slot.wait, 5)
                futures, cancellations = {}, {}
                instance._dispatch_ready(pool, futures, cancellations)
                assert set(futures) == {1}
                if stage != "queued":
                    wait(entered)
                if stage == "repairing":
                    assert {path for path in instance.directory.rglob("*") if path.is_dir()} == (
                        directories
                    )
                instance._finish_deferred_stop(futures, cancellations)
            finally:
                hold_slot.set()
        if stage == "repairing":
            parent = instance.history[0]
            assert parent["evaluation_stale"] and not parent["evaluation"]["valid"]
            assert parent["delivery_error"] == "Repair interrupted by deferred stop."
            assert (output / "answer.txt").read_text() == "unfinished repair"
            assert json.loads((workspace / "evaluation.json").read_text()) == parent["evaluation"]
            with pytest.raises(RelayError, match="Repair interrupted by deferred stop"):
                selected_result(
                    {"selection": 1}, None, instance.history,
                    allow_scored=True, allow_under_review=True,
                )
        else:
            assert instance.history[0] == original
            verify_evaluation(instance.task, original)
            assert json.loads((workspace / "evaluation.json").read_text()) == evaluation
            assert review_path.exists() == (stage == "reviewing-io-error")
            assert selected_result(
                {"selection": 1}, None, instance.history, allow_scored=True,
            ) == original
        research()

    monkeypatch.setattr(instance, "_research", research_at_cutoff)
    result = instance.run()
    assert result["status"] == "completed", result.get("error")
    assert result["delivered"] and result["selection"]["number"] == 0
    assert (instance.directory / "delivery/answer.txt").read_text() == "baseline"
    assert not instance.running
    events = [e for _, e in read_jsonl(instance.directory / "events.jsonl")]
    assert [e["experiment"] for e in events if e["type"] == "experiment_cancelled"] == [2]
    assert any(e["type"] == "final_review_end" and e["verdict"] == "approve" for e in events)


def test_deferred_stop_selects_candidate_under_parent_review(tmp_path, monkeypatch):
    trace = Trace()
    child = proposal("C")
    child["experiments"][0]["parent"] = 1
    stop = {"stop": True, "experiments": [], "selection": 1}

    class ReviewingAgents(GatedAgents):
        def _work(self, label, request, workspace, deadline):
            if label == "B":
                wait_for_cancellation()
            return super()._work(label, request, workspace, deadline)

    agents = ReviewingAgents([proposal("A", "B"), child, stop], ["A", "B", "C"], trace)
    agents.release["A"].set()
    agents.review_release["A"].clear()
    instance = harness(
        tmp_path, agents, OrderedEvaluator(trace, passed={"A"}),
        candidates=3, workers=2, planner_mode="rolling",
    )
    now = instance.deadline - 4

    def reach_cutoff(futures, *, timeout, return_when):
        nonlocal now
        if instance.admitted == 3:
            wait(agents.review_started["A"])
            now = instance._delivery_window_at()
            timeout = 0
        return wait_futures(futures, timeout=timeout, return_when=return_when)

    finish = instance._finish_deferred_stop

    def finish_at_cutoff(futures, cancellations):
        assert instance.requested_selection == 1
        assert not agents.reviewed["A"].is_set()
        agents.review_release["A"].set()
        finish(futures, cancellations)

    monkeypatch.setattr(engine, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(engine, "wait", reach_cutoff)
    monkeypatch.setattr(instance, "_finish_deferred_stop", finish_at_cutoff)
    result = instance.run()
    assert result["status"] == "completed", result.get("error")
    assert result["delivered"] and result["selection"]["number"] == 1
    assert agents.planner_requests[-1]["history"][0]["status"] == "under_review"
    assert (instance.directory / "delivery/answer.txt").read_text() == "A"
    events = [e for _, e in read_jsonl(instance.directory / "events.jsonl")]
    assert [e["trigger"] for e in events if e["type"] == "review_end"] == ["parent"]
    assert [e["experiment"] for e in events if e["type"] == "experiment_cancelled"] == [2, 3]
    assert any(e["type"] == "final_review_end" and e["verdict"] == "approve" for e in events)


def test_rolling_deadline_notice_skips_existing_selection(tmp_path: Path):
    trace = Trace()
    agents = GatedAgents([], [], trace)
    instance = harness(
        tmp_path, agents, OrderedEvaluator(trace), candidates=1, workers=1, planner_mode="rolling",
    )
    assert instance._planner_notice_at() is not None
    instance.selection = {"number": 1}
    assert instance._planner_notice_at() is None


def test_rolling_children_share_one_parent_review_across_plans(tmp_path: Path):
    trace = Trace()
    first_children = proposal("B", "C", "D")
    for item in first_children["experiments"][:2]:
        item["parent"] = 1
    later_child = proposal("E")
    later_child["experiments"][0]["parent"] = 1
    agents = GatedAgents([proposal("A"), first_children, later_child], list("ABCDE"), trace)
    evaluator = OrderedEvaluator(trace)
    instance = harness(tmp_path, agents, evaluator, candidates=5, workers=2, planner_mode="rolling")
    later_admitted = threading.Event()
    original = instance._record

    def record(phase: str, **fields) -> None:
        original(phase, **fields)
        if phase == "admitted" and instance.admitted == 5:
            later_admitted.set()

    instance._record = record
    agents.review_release["A"].clear()

    def control():
        wait(agents.started["A"])
        assert not agents.review_started["A"].is_set()
        agents.release["A"].set()
        wait(agents.review_started["A"])
        wait(agents.started["D"])
        agents.release["D"].set()
        wait(later_admitted)
        assert all(not agents.started[label].is_set() for label in "BCE")
        agents.review_release["A"].set()
        for label in "BCE":
            wait(agents.started[label])
            agents.release[label].set()

    result = controlled(instance, agents, control)
    assert result["status"] == "completed", result
    assert trace.labels("review_result") == ["A"]
    assert all(trace.when("worker_start", x) > trace.when("review_done", "A") for x in "BCE")
    assert [item["status"] for item in result["history"]] == ["accepted"] + ["scored"] * 4


def test_rolling_resume_keeps_out_of_order_results_and_pending_experiments(tmp_path: Path):

    trace = Trace()
    second_turn_answered = threading.Event()

    class InterruptingAgents(GatedAgents):
        def reply(self, role, request, **kwargs):
            if role == "planner" and len(self.planner_requests) == 2:
                raise RuntimeError("planning interrupted")
            response = super().reply(role, request, **kwargs)
            if role == "planner" and len(self.planner_requests) == 2:
                second_turn_answered.set()
            return response

    labels = list("ABCDEF")
    agents = InterruptingAgents([proposal(*labels), proposal()], labels, trace)
    source = harness(
        tmp_path, agents, OrderedEvaluator(trace), candidates=6, workers=3, planner_mode="rolling"
    )

    def control():
        for label in "ABC":
            wait(agents.started[label])
        agents.release["B"].set()
        wait(second_turn_answered)
        wait(agents.started["D"])
        agents.release["C"].set()
        wait(agents.closed)

    interrupted = controlled(source, agents, control)
    assert interrupted["error"]["message"] == "planning interrupted"
    assert interrupted["planner_notified_experiments"] == [2]
    assert [e["number"] for e in interrupted["history"]] == [2, 3]
    assert [e["number"] for e in interrupted["pending_experiments"]] == [1, 4, 5, 6]
    config = {"planner_mode": "rolling"}
    write_json(source.directory / "runtime-config.json", config)
    write_json(source.directory / "task-view.json", source.task.public_view())
    write_json(source.directory / "evaluation-contract.json", source.task.evaluation_contract())
    resume = load_resume(source.directory, source.task, config, source.limits)
    assert {1, 4} <= set(resume.restart_workers) <= {1, 4, 5}
    assert not (source.directory / "work/worker_reviewer6").exists()

    # An early stop with a valid selection drains all the pending recovered work.
    stop = {"stop": True, "experiments": [], "selection": 2}
    continued = GatedAgents([stop, stop], labels, trace, gated=False)
    continued.model_calls = resume.model_calls
    evaluator = OrderedEvaluator(trace)
    target = harness(
        tmp_path / "continued",
        continued,
        evaluator,
        candidates=6,
        workers=3,
        planner_mode="rolling",
    )
    result = target.run(resume=resume)
    assert result["status"] == "completed", result.get("error")
    assert sorted(evaluator.evaluated) == ["A", "D", "E", "F"]
    assert sorted(
        e["number"] for r in continued.planner_requests for e in r["completed_experiments"]
    ) == [1, 3, 4, 5, 6]
    assert result["admitted"] == 6
    assert result["planner_notified_experiments"] == [1, 2, 3, 4, 5, 6]


def test_passed_does_not_end_research_and_planner_explicitly_selects(tmp_path: Path):
    trace = Trace()
    agents = GatedAgents([proposal("A", "B", "C")], list("ABC"), trace)
    evaluator = OrderedEvaluator(trace, passed={"A"})
    instance = harness(tmp_path, agents, evaluator, candidates=5, workers=2)

    def control():
        wait(agents.started["A"])
        wait(agents.started["B"])
        agents.release["B"].set()
        wait(agents.finished["B"])
        agents.release["A"].set()
        wait(agents.started["C"])
        agents.release["C"].set()

    result = controlled(instance, agents, control)
    assert sorted(evaluator.evaluated) == list("ABC")
    assert result["goal_met"] and result["selection"]["instruction"] == "A"
    assert (instance.directory / "delivery/answer.txt").read_text() == "A"
    assert len(trace.labels("planner")) == 2
    assert_closed(result, agents, evaluator)


def test_worker_failure_closes_evaluator_before_agents_and_joins_blocked_peer(tmp_path: Path):
    trace = Trace()
    agents = GatedAgents([proposal("A", "B")], ["A", "B"], trace)
    agents.fail.add("A")
    evaluating, evaluation_release = threading.Event(), threading.Event()

    class BlockingEvaluator(OrderedEvaluator):
        def evaluate(self, candidate: Path, *, experiment: int) -> Evaluation:
            result = super().evaluate(candidate, experiment=experiment)
            evaluating.set()
            assert evaluation_release.wait(4), "Evaluator must close before pipeline join"
            return result

        def close(self) -> None:
            super().close()
            evaluation_release.set()

    evaluator = BlockingEvaluator(trace)
    instance = harness(tmp_path, agents, evaluator, candidates=2, workers=2)

    def control():
        wait(agents.started["A"])
        wait(agents.started["B"])
        agents.release["B"].set()
        wait(evaluating)
        agents.release["A"].set()
        wait(agents.finished["A"])
        wait(agents.closed)

    result = controlled(instance, agents, control)
    assert result["status"] == "interrupted" and not result["delivered"]
    assert "worker A failed" in result["error"]["message"]
    assert evaluator.evaluated == ["B"] and not (instance.directory / "delivery").exists()
    assert trace.when("evaluator_close", "all") < trace.when("agents_close", "all")
    assert_closed(result, agents, evaluator)


def test_default_single_worker_limit_runs_one_assumption_at_a_time(
    tmp_path: Path,
):
    trace = Trace()
    agents = GatedAgents([proposal("A", "B")], ["A", "B"], trace)
    evaluator = OrderedEvaluator(trace)
    assert Limits().max_workers == 1
    instance = harness(tmp_path, agents, evaluator, candidates=2, workers=Limits().max_workers)

    def control():
        wait(agents.started["A"])
        assert not agents.started["B"].wait(0.03)
        agents.release["A"].set()
        wait(agents.started["B"])
        assert evaluator.evaluated == ["A"]
        agents.release["B"].set()

    result = controlled(instance, agents, control)
    assert agents.peak == 1 and evaluator.evaluated == ["A", "B"]
    assert trace.when("worker_start", "B") > trace.when("evaluate", "A")
    assert_closed(result, agents, evaluator)


class NativeWorkers(GatedAgents):
    def __init__(self, backend: PiAgents, trace: Trace, *, fail: bool):
        super().__init__([proposal("A", "B")], ["A", "B"], trace, gated=False)
        self.backend, self.native_fail = backend, fail
        self.native_inputs: dict[str, Path] = {}

    def assumption(self):
        return self.backend.assumption()

    def begin_worker_batch(self, count: int, *, rolling: bool = False) -> None:
        super().begin_worker_batch(count, rolling=rolling)
        self.backend.begin_worker_batch(count, rolling=rolling)

    def _work(self, label: str, request: dict, workspace: Path, deadline: float) -> dict:
        mode = ("bad" if label == "A" else "hang") if self.native_fail else "success"
        return run_role(
            self.backend,
            "worker",
            {**request, "parallel_mode": mode},
            inputs=self.native_inputs,
            experiment=request["number"],
            materials={},
            workspace=workspace,
            deadline=deadline,
        )

    def close(self) -> None:
        self.backend.close()
        super().close()


def native_backend(tmp_path: Path, monkeypatch):
    project = tmp_path / "project"
    prompts = project / "config/harness-roles"
    prompts.mkdir(parents=True)
    (prompts / "common.md").write_text("Synthetic parallel acceptance; never call a real model")
    for role in RESPONSE_FIELDS:
        (prompts / f"{role}.md").write_text(f"You are {role}")
    for relative in (
        "pi-extensions/harness-bridge/index.ts",
        "pi-extensions/harness-bridge/accounting.ts",
        "pi-extensions/no-detach/index.ts",
    ):
        target = project / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT / relative, target)
    modules = tmp_path / "node_modules"
    cli = modules / "@earendil-works/pi-coding-agent/dist/bundle/cli.js"
    cli.parent.mkdir(parents=True)
    shutil.copyfile(FIXTURE, cli)
    feed_scripted_requests(monkeypatch, modules)
    released = []

    @contextmanager
    def provider(run, config, **kwargs):
        try:
            yield ProviderResources()
        finally:
            released.append(run)

    monkeypatch.setattr(pi_launch, "PROJECT", project)
    monkeypatch.setattr(agent_module, "provider_runtime", provider)
    backend = PiAgents(
        tmp_path / "native-roles",
        config={
            "provider": "openai-codex",
            "model": "gpt-6.1-sol",
            "thinking": "high",
            "max_workers": 2,
            "snapshot": {"providers": {"openai-codex": {"models": [{"id": "gpt-6.1-sol"}]}}},
        },
        runtime_env=RUNTIME,
        node_modules=modules,
        cpus=2,
        deadline=time.monotonic() + 15,
        max_model_calls=20,
    )
    return backend, released


@pytest.mark.integration
@pytest.mark.parametrize("fail", [False, True], ids=["native-overlap", "native-peer-close"])
def test_real_namespaces_overlap_and_close_without_real_models(
    tmp_path: Path, monkeypatch, fail: bool
):
    backend, released = native_backend(tmp_path, monkeypatch)
    trace = Trace()
    agents = NativeWorkers(backend, trace, fail=fail)
    signals = tmp_path / "signals"
    signals.mkdir()
    agents.native_inputs = {"signals": signals}
    evaluator = OrderedEvaluator(trace)
    instance = harness(tmp_path, agents, evaluator, candidates=2, workers=2)
    handles = []
    both_live = threading.Event()
    lock = threading.Lock()
    launch = RuntimeRegistry.launch

    def capture_launch(self, context):
        handle = launch(self, context)
        with lock:
            handles.append(handle)
            if sum(item.process.poll() is None for item in handles) == 2:
                both_live.set()
        return handle

    monkeypatch.setattr(RuntimeRegistry, "launch", capture_launch)

    def control():
        wait(both_live)  # Gate opens only after two real namespaces are simultaneously alive.
        (signals / "go").write_text("release")

    try:
        result = controlled(instance, agents, control)
        assert both_live.is_set() and len(handles) == 2
        assert len(released) == 2 and not backend._sessions
        for handle in handles:
            assert handle.closure is not None and handle.process.poll() is not None
            assert not live_namespace_members(handle.namespace_inode)
        assert_closed(result, agents, evaluator)
        if fail:
            assert result["status"] == "interrupted" and not result["delivered"]
            assert not evaluator.evaluated and not (instance.directory / "delivery").exists()
        else:
            assert result["status"] == "completed" and sorted(evaluator.evaluated) == ["A", "B"]
            assert (instance.directory / "delivery/answer.txt").read_text() == "A"
    finally:
        backend.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("inside_window", "gpu_cancel_failure"), [(False, False), (True, False), (True, True)],
    ids=["wait-to-cutoff", "already-in-window", "gpu-cancel-failure"],
)
def test_deferred_stop_cancels_native_worker_and_gpu_then_delivers(
    tmp_path, monkeypatch, inside_window, gpu_cancel_failure,
):
    backend, released = native_backend(tmp_path, monkeypatch)
    trace = Trace()
    gpu_started = threading.Event()
    gpu_cancelled = []
    snapshots = []

    class Backend(LocalBackend):
        def submit(self, spec):
            gpu_started.set()
            return "fake-job"

        def poll(self, handles):
            return {handle: JobStatus("running") for handle in handles}

        def cancel(self, handle):
            gpu_cancelled.append(handle)
            if gpu_cancel_failure:
                raise RelayError("Fake backend could not cancel the job")
            return JobStatus("cancelled")

    class StopAgents(NativeWorkers):
        def _work(self, label, request, workspace, deadline):
            if label == "A":
                return GatedAgents._work(self, label, request, workspace, deadline)
            assert label == "B"
            return run_role(
                self.backend, "worker", {**request, "parallel_mode": "gpu-hang"},
                inputs={}, experiment=2, materials={}, workspace=workspace, deadline=deadline,
                tools=gpu.tools(2),
            )

        def act(self, role, request, *, tools, **kwargs):
            def respond(context, args):
                receipt = tools["respond"](context, args)
                if role == "planner" and args["response"]["stop"]:
                    snapshots.append(json.loads((instance.directory / "state.json").read_text()))
                return receipt

            return super().act(role, request, tools={**tools, "respond": respond}, **kwargs)

        def reply(self, role, request, **kwargs):
            nonlocal now
            response = super().reply(role, request, **kwargs)
            if role == "planner" and response["stop"]:
                wait(gpu_started)
                now = instance._delivery_window_at() + (0.1 if inside_window else -1)
            return response

    agents = StopAgents(backend, trace, fail=False)
    stop = {"stop": True, "experiments": [], "selection": 1}
    agents.proposals = deque([proposal("A", "B", "C"), stop])
    evaluator = OrderedEvaluator(trace, passed={"A"})
    instance = harness(tmp_path, agents, evaluator, candidates=3, workers=1, planner_mode="rolling")
    instance.directory.mkdir()
    gpu = GPUJobs(instance.directory, {
        "backend": "local", "max_gpus_per_job": 1, "max_minutes_per_job": 1,
        "local": {"cpus_per_gpu": 1, "memory_per_gpu": "1G"},
    }, RUNTIME, backend=Backend({}))
    instance.gpu = gpu
    now = instance.deadline - 4
    stop_waits = []

    def advance_if_deferred(futures, *, timeout, return_when):
        nonlocal now
        if instance.deferred_stop:
            stop_waits.append(timeout)
            assert not gpu_cancelled
            now += timeout
            timeout = 0
        return wait_futures(futures, timeout=timeout, return_when=return_when)

    monkeypatch.setattr(engine, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(engine, "wait", advance_if_deferred)
    result = instance.run()
    if gpu_cancel_failure:
        assert result["status"] == "interrupted" and result["gpu_shutdown_pending"]
        assert not result["shutdown_confirmed"]
    else:
        assert result["status"] == "completed", result.get("error")
        assert_closed(result, agents, evaluator)
    assert result["delivered"] and result["goal_met"] and result["selection"]["number"] == 1
    assert (instance.directory / "delivery/answer.txt").read_text() == "A"
    assert len(agents.planner_requests) == 2 and stop_waits == ([] if inside_window else [1])
    assert snapshots[0]["requested_selection"] == 1 and snapshots[0]["planner_deferred_stop"]
    assert [e["status"] for e in result["history"]] == ["accepted", "cancelled", "cancelled"]
    assert not result["pending_experiments"] and not result["running_experiments"]
    assert len(released) == 1 and not backend._sessions
    assert gpu_cancelled == ["fake-job"] * (2 if gpu_cancel_failure else 1)
    events = [e for _, e in read_jsonl(instance.directory / "events.jsonl")]
    failed = [e for e in events if e["type"] == "deferred_stop_gpu_cancel_failed"]
    if gpu_cancel_failure:
        (failure,) = failed
        assert failure["experiment"] == 2 and "Fake backend" in failure["message"]
        assert any(e["type"] == "gpu_job_cancel_failed" for e in events)
        assert events.index(failure) < next(
            i for i, e in enumerate(events) if e["type"] == "final_review_end"
        )
    else:
        assert not failed
    assert [
        (e["experiment"], e["started"], e["reason"])
        for e in events if e["type"] == "experiment_cancelled"
    ] == [(2, True, "deferred_stop"), (3, False, "deferred_stop")]
    assert any(
        e["type"] == "worker_end" and e["experiment"] == 2 and e["status"] == "cancelled"
        for e in events
    )
    assert any(e["type"] == "final_review_end" and e["verdict"] == "approve" for e in events)
