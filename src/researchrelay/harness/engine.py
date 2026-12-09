"""An ordered workflow with bounded parallel assumption pipelines."""

from __future__ import annotations

import shutil
import time
from collections import deque
from collections.abc import Callable, Collection, Generator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from threading import Condition, RLock
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from ..agentbox import RestrictedMount
    from ..memguard import MemoryGuard
    from .agents import ToolContext, ToolHandlers
    from .gpu import GPUJobs
    from .resume import Resume
    from .task import Limits

from ..common import RelayError
from .cancellation import (
    Cancellation,
    ExperimentCancelled,
    check_cancelled,
    is_cancelled,
    wake_on_cancel,
)
from .evaluator import (
    _DeliveryOutputFailure,
    _ExecutionFailure,
    check_outputs,
    evaluation_fingerprint,
    extract_python_traceback,
    verify_evaluation,
)
from .events import emit, span
from .plugins import contributions
from .role_messages import PLANNER_DEADLINE_FRACTION, planner_stop_ack, role_message
from .task import (
    RESPONSE_FIELDS,
    Evaluation,
    Task,
    parse_experiments,
    selected_result,
    validate_review,
    validate_worker_response,
    write_json,
    write_text,
)


class Agents(Protocol):
    @property
    def model_calls(self) -> int: ...

    @property
    def available_model_calls(self) -> int: ...

    @property
    def provider_quota(self) -> dict: ...

    def begin_worker_batch(self, count: int, *, rolling: bool = False) -> None: ...

    def assumption(self) -> AbstractContextManager[None]: ...

    def act(
        self,
        role: str,
        request: dict,
        *,
        inputs: dict[str, Path],
        materials: dict[str, Path],
        workspace: Path,
        deadline: float,
        experiment: int | None,
        message: Callable[[bool, bool, dict, str], str],
        follow_up: Callable[[str], str | None],
        tools: ToolHandlers,
        extra_mounts: tuple[RestrictedMount, ...] = (),
        background_work: Callable[[], bool] | None = None,
    ) -> str | None: ...

    def close(self) -> None: ...


def run_role(
    agents: Agents,
    role: str,
    request: dict,
    *,
    inputs: dict[str, Path],
    materials: dict[str, Path],
    workspace: Path,
    deadline: float,
    experiment: int | None,
    tools: ToolHandlers | None = None,
    extra_mounts: tuple[RestrictedMount, ...] = (),
    resource_note: str = "",
    resume_note: str = "",
    background_work: Callable[[], bool] | None = None,
    validate_plan: Callable[[dict], None] | None = None,
) -> dict:
    """Supply the runner with the task's prompt and response rules for one role turn."""
    check_cancelled()
    answering = role == "planner" and request.get("mode") == "answer_question"
    kind = request.get("kind", "candidate")
    correcting = role == "planner" and request.get("mode") == "correct_contributions"
    required = ["answer"] if answering else [] if correcting else RESPONSE_FIELDS[role]

    def message(initial: bool, interrupted: bool, previous: dict, worker_resources: str) -> str:
        current = request
        if role == "worker" or answering:
            current = {**request, "remaining_wall_seconds": max(0, deadline - time.monotonic())}
        return role_message(
            role, current, previous, initial=initial, interrupted=interrupted,
            resources=" ".join(filter(None, (worker_resources, resource_note))),
            resume_note=resume_note,
        )

    def validate(value: dict) -> None:
        if role == "worker" and kind == "candidate":
            outputs = request.get("task", {}).get("outputs", [])
            if outputs:
                check_outputs(workspace / "output", tuple(outputs))
        missing = [key for key in required if key not in value]
        if missing:
            raise ValueError("Response is missing required fields: " + ", ".join(missing))
        if role == "planner":
            if not correcting:
                contributions.validate_plan(value, request)
            if answering:
                if not isinstance(value.get("answer"), str) or not value["answer"].strip():
                    raise ValueError("Planner must submit a nonempty answer")
            elif validate_plan is not None:
                validate_plan(value)
            else:
                unfinished = {
                    item["number"] for field in ("running_experiments", "queued_experiments")
                    for item in request.get(field, [])
                }
                _parse_plan(
                    value, request.get("remaining_candidates"), request.get("history", []),
                    request.get("baseline"), pending=bool(unfinished),
                    select="history" in request, unfinished=unfinished,
                )
        elif role == "worker":
            validate_worker_response(value, kind=kind)
        else:
            validate_review(value, finish=role == "finish_reviewer")
            if role == "finish_reviewer":
                contributions.validate_finish(value, request)

    workspace = workspace.absolute()
    filename = {"worker": "worker-response.json", "experiment_reviewer": "review.json"}.get(
        role, "response.json"
    )
    path = workspace / filename
    if role != "experiment_reviewer":
        path.unlink(missing_ok=True)
    accepted = None
    wait_text = ""
    can_wait = role == "planner" and not answering and not correcting and bool(
        request.get("running_experiments") or request.get("queued_experiments")
    )

    def acknowledgement(value: dict) -> dict:
        note = planner_stop_ack(request, value) if role == "planner" else ""
        return {"accepted": True, **({"message": note} if note else {})}

    def respond(context: ToolContext, args: dict) -> dict:
        nonlocal accepted, can_wait
        can_wait = False
        if accepted is not None:
            return acknowledgement(accepted)
        value = args.get("response")
        try:
            if not isinstance(value, dict):
                raise ValueError("Response must be a JSON object")
            validate(value)
            write_json(path, value)
        except (ValueError, RelayError) as error:
            emit(
                context.run_dir, "format_correction", role=role,
                instance=context.instance, experiment=experiment, issue=str(error),
            )
            raise
        accepted = value
        return acknowledgement(value)

    def follow_up(text: str) -> str | None:
        nonlocal wait_text
        if accepted is None and not correcting:
            if can_wait and text:
                wait_text = text
                return None
            return "Your turn ended without an accepted response. Submit it with the respond tool."
        return None

    provider_error = agents.act(
        role, request, inputs=inputs, materials=materials, workspace=workspace,
        deadline=deadline, experiment=experiment, message=message, follow_up=follow_up,
        tools={"respond": respond, **(tools or {})}, extra_mounts=extra_mounts,
        background_work=background_work,
    )
    if wait_text:
        return {"stop": False, "experiments": [], "wait_text": wait_text}
    if accepted is None:
        from .agents import AgentError

        suffix = f"; last provider error: {provider_error}" if provider_error else ""
        raise AgentError("No accepted response" + suffix)
    return accepted


def _parse_plan(
    proposal: dict, remaining: int | None, history: list[dict], baseline: dict | None,
    *, pending: bool, select: bool = True, unfinished: Collection[int] = (),
) -> tuple[list[dict], dict | None]:
    experiments = parse_experiments(
        proposal, remaining,
        submitted={
            item["number"] for item in history
            if item.get("status") not in {"not_accepted", "cancelled"}
        },
        allow_empty=pending,
    )
    if not select or not proposal["stop"]:
        return experiments, None
    number = proposal["selection"]
    if number in unfinished and not any(item["number"] == number for item in history):
        raise RelayError(f"Experiment {number} has no result yet; select a candidate with a result")
    return experiments, selected_result(
        proposal, baseline, history, allow_scored=True, allow_under_review=pending,
    )


class Evaluations(Protocol):
    def evaluate(self, candidate: Path, *, experiment: int) -> Evaluation: ...
    def deliver(
        self, candidate: Path, destination: Path, *, experiment: int
    ) -> dict[str, Path]: ...
    def assess_contributions(self, request: dict, selection: dict) -> dict: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class _Worker:
    number: int
    instruction: str
    workspace: Path
    request: dict
    materials: dict[str, Path]
    attempt: int
    prior_evaluation: dict | None
    prior_fingerprint: dict[str, str] | None
    prior_execution: str | None


class Harness:
    def __init__(
        self,
        task: Task,
        directory: Path,
        *,
        agents: Agents,
        evaluator: Evaluations,
        limits: Limits,
        deadline: float,
        guard: MemoryGuard | None = None,
        gpu: GPUJobs | None = None,
    ):
        self.task, self.directory = task, directory
        self.agents, self.evaluator, self.limits = agents, evaluator, limits
        self.guard, self.gpu = guard, gpu
        self.deadline = deadline
        self.history: list[dict] = []
        self.baseline: dict | None = None
        self.selection: dict | None = None
        self._attempts: dict[int, int] = {}
        self.lock = RLock()
        self.planner_lock = RLock()
        self._questions = Condition()
        self._question_queue: deque[object] = deque()
        self.started = time.monotonic()
        self.state: dict = {
            "task": task.name,
            "status": "running",
            "phase": "starting",
            "original_seconds": limits.seconds,
            "effective_seconds": limits.seconds,
            "time_extensions": [],
        }
        self._previous_quota: dict = {}
        self.admitted = 0
        self.notified = 0
        self.pending: list[dict] = []
        self.saved_workers: dict[int, dict] = {}
        self.rolling = limits.planner_mode == "rolling"
        self.running: set[int] = set()
        self.notified_experiments: set[int] = set()
        self.deferred_stop = False
        self.requested_selection: int | None = None
        self.review_updates: list[dict] = []

    def _record(self, phase: str, **fields) -> None:
        with self.lock:
            self.state.update(
                phase=phase,
                model_calls=self.agents.model_calls,
                admitted=self.admitted,
                planner_notified=self.notified,
                pending_experiments=list(self.pending),
                requested_selection=self.requested_selection,
                review_updates=list(self.review_updates),
                **fields,
            )
            if self.rolling:
                self.state.update(
                    planner_mode="rolling",
                    running_experiments=sorted(self.running),
                    planner_notified_experiments=sorted(self.notified_experiments),
                    planner_deferred_stop=self.deferred_stop,
                )
            quota = self.agents.provider_quota
            self.state["provider_quota"] = {
                key: self._previous_quota.get(key, 0) + quota.get(key, 0)
                for key in ("switches", "waits", "wait_seconds")
            }
            self.state["elapsed_seconds"] = round(time.monotonic() - self.started, 3)
            write_json(self.directory / "state.json", self.state)
            emit(self.directory, "phase_snapshot", phase=phase, **fields)

    def _restore(self, resume: Resume) -> None:
        resume.copy_to(self.directory)
        restored = resume.state
        self.state.update(contributions.restore_fields(restored))
        # Rebase only host candidate paths; leave the source checkpoint untouched.
        history = []
        for item in restored["history"]:
            record = dict(item)
            if "candidate" in record:
                candidate = Path(record["candidate"])
                if candidate.is_relative_to(resume.source):
                    record["candidate"] = str(self.directory / candidate.relative_to(resume.source))
            history.append(record)
        if self.gpu is not None:
            self.gpu.restore(resume.source)
        self.history = history
        baseline = restored.get("baseline")
        self.baseline = dict(baseline) if baseline is not None else None
        self._verify_resume_evaluations()
        if restored.get("selection") is not None:
            self.selection = selected_result(
                {"selection": restored["selection"]["number"]}, self.baseline, self.history
            )
        self.admitted, self.notified = resume.admitted, resume.notified
        if self.rolling:
            self.notified_experiments = set(restored["planner_notified_experiments"])
            self.deferred_stop = restored["planner_deferred_stop"]
            if restored.get("planner_deadline_notice_sent"):
                self.state["planner_deadline_notice_sent"] = True
        self.pending = list(resume.pending)
        self.requested_selection = restored.get("requested_selection")
        self.review_updates = list(restored.get("review_updates", []))
        self.saved_workers = dict(resume.saved_workers)
        self.started -= resume.elapsed
        self._previous_quota = restored["provider_quota"]
        self.state["time_extensions"] = list(restored["time_extensions"])
        self.state["effective_seconds"] = resume.effective_seconds(self.limits)
        if resume.extra_seconds:
            emit(
                self.directory,
                "time_budget_extended",
                **self.state["time_extensions"][-1],
                effective_seconds=self.state["effective_seconds"],
            )
        self._attempts = {
            item["number"]: item["attempt"] + 1 for item in self.history if "attempt" in item
        }
        self.state["continuation"] = {
            "source": str(resume.source),
            "previous_elapsed_seconds": resume.elapsed,
            "previous_model_calls": resume.model_calls,
            "reused_worker_responses": sorted(self.saved_workers),
        }
        emit(
            self.directory,
            "run_resume",
            source=str(resume.source),
            pending_experiments=[item["number"] for item in self.pending],
        )
        self._record(
            "resumed", history=self.history, baseline=self.baseline,
            selection=self.selection, delivery_round=restored.get("delivery_round"),
        )

    def _parent_kind(self, parent: int | None) -> str | None:
        return next((item["kind"] for item in self.history if item["number"] == parent), None)

    def _role_evaluation(self, evaluation: dict, parent: int | None = None) -> dict:
        reference = self.baseline if parent == 0 else next(
            (item for item in self.history if item["number"] == parent), None
        )
        return {
            **{key: value for key, value in evaluation.items() if key != "metrics"},
            "reported_metrics": self.task.reported_metrics(evaluation["metrics"]),
            "parent": parent,
            "parent_metrics": (
                reference.get("reported_metrics", {})
                if reference and reference.get("kind") != "study" else {}
            ),
            "parent_kind": (reference or {}).get("kind"),
        }

    def _shared_path(self, path: Path) -> str:
        if path == self.task.baseline:
            return "/materials/baseline"
        return "/work/" + path.relative_to(self.directory / "work").as_posix()

    def _role_result(self, result: dict | None) -> dict | None:
        if result is None:
            return None
        view = {
            key: result[key]
            for key in (
                "number",
                "kind",
                "question",
                "conclusion",
                "statement",
                "summary_path",
                "output_listing",
                "instruction",
                "parent",
                "parent_output_directory",
                "summary",
                "evaluation_path",
                "review",
                "status",
                "blocked_by",
                "repair_round",
                "attempt",
                "retries_exhausted",
                "evaluation_stale",
                "delivery_error",
            )
            if key in result
        }
        if "parent" in result:
            view["parent_kind"] = self._parent_kind(result["parent"])
        if "evaluation" in result:
            view["evaluation"] = self._role_evaluation(result["evaluation"], result.get("parent"))
        if "candidate" in result:
            view["candidate"] = self._shared_path(Path(result["candidate"]))
        return view

    def _prepare(
        self, role: str, request: dict, *, workspace: Path | None = None
    ) -> tuple[dict, Path]:
        with self.lock:
            if time.monotonic() >= self.deadline:
                raise TimeoutError("Run time budget exhausted")
            name = (
                f"worker_reviewer{request['number']}"
                if role in {"worker", "experiment_reviewer"}
                else role
            )
            workspace = workspace or self.directory / "work" / name
            workspace.mkdir(parents=True, exist_ok=True)
            request = dict(request)
            if "history" in request:
                request["history"] = [self._role_result(item) for item in request["history"]]
                if role == "finish_reviewer":
                    for item in request["history"]:
                        if item is None:
                            continue
                        directory = self.directory / "work" / f"worker_reviewer{item['number']}"
                        item["claim_evidence"] = [
                            self._shared_path(path)
                            for name in ("worker-response.json", "review.json", "evaluation.json")
                            if (path := directory / name).is_file()
                        ]
                    rationale = self.directory / "work" / "planner" / "selection-rationale.md"
                    if rationale.is_file():
                        request["rationale_path"] = self._shared_path(rationale)
            if self.baseline is not None:
                request.setdefault("baseline", self.baseline)
            for key in ("baseline", "selection"):
                if key in request:
                    request[key] = self._role_result(request[key])
            if "evaluation" in request:
                if request["evaluation"] is not None:
                    request["evaluation"] = self._role_evaluation(
                        request["evaluation"], request.get("parent")
                    )
            public_workspace = self._shared_path(workspace)
            request = {
                "task": self.task.public_view(role),
                "run_limits": {
                    "seconds": self.limits.seconds, "experiments": self.limits.candidates,
                    "calls": self.limits.model_calls,
                },
                **request,
                "workspace": public_workspace,
                "output_directory": public_workspace + "/output",
            }
            if "execution_contract" in request["task"]:
                request["task"]["execution_contract"]["output_directory"] = request[
                    "output_directory"
                ]
            self._record(role)
            return request, workspace

    def _act(
        self,
        role: str,
        request: dict,
        *,
        materials: dict[str, Path] | None = None,
        workspace: Path | None = None,
        experiment: int | None = None,
        validate_plan: Callable[[dict], None] | None = None,
        trigger: str | None = None,
    ) -> dict:
        request, workspace = self._prepare(role, request, workspace=workspace)
        resource_note = ""
        if role == "planner" and request.get("mode") is None:
            resource_note = self.gpu.planner_resource_message() if self.gpu is not None else ""

        def call() -> dict:
            return run_role(
                self.agents, role, request, inputs=self.task.inputs,
                materials=materials or {}, workspace=workspace, deadline=self.deadline,
                experiment=experiment, validate_plan=validate_plan, resource_note=resource_note,
            )

        stage = {"experiment_reviewer": "review", "finish_reviewer": "final_review"}.get(role)
        if stage is None:
            return call()
        with span(
            self.directory,
            stage,
            experiment=experiment,
            attempt=request.get("attempt", request.get("repair_round", 0)),
            role=role,
            **({"trigger": trigger} if trigger is not None else {}),
        ) as end:
            result = call()
            end["verdict"] = result.get("verdict")
            if role == "experiment_reviewer":
                end["implementation"] = result.get("implementation")
            return result

    def _review(
        self,
        scope: str,
        request: dict,
        materials: dict[str, Path],
        *,
        experiment: int,
        workspace: Path | None = None,
        trigger: str | None = None,
    ) -> dict:
        role = "finish_reviewer" if scope == "finish" else "experiment_reviewer"
        return self._act(
            role, {"scope": scope, **request}, materials=materials, workspace=workspace,
            experiment=experiment, trigger=trigger,
        )

    def _materials(self) -> dict[str, Path]:
        return {"baseline": self.task.baseline} if self.task.baseline is not None else {}

    def _prepare_worker(
        self,
        number: int,
        instruction: str,
        *,
        parent: int | None,
        kind: str = "candidate",
        question: str | None = None,
        repair: dict | None = None,
        previous: dict | None = None,
        repair_round: int = 0,
    ) -> _Worker:
        with self.lock:
            attempt = self._attempts.get(number, 0)
            self._attempts[number] = attempt + 1
        workspace = self.directory / "work" / f"worker_reviewer{number}"
        workspace.mkdir(parents=True, exist_ok=True)
        output = workspace / "output"
        output.mkdir(exist_ok=True)
        write_text(workspace / "task.md", instruction + "\n")
        if repair is not None:
            write_json(workspace / "review.json", repair)
        prior_evaluation = previous.get("evaluation") if previous else None
        prior_fingerprint = previous.get("evaluation_fingerprint") if previous else None
        if prior_evaluation is not None and previous is not None:
            invalid = Evaluation(
                False,
                None,
                metrics={"evaluation_stale": True},
                feedback="Output modification started; evaluation stale.",
            ).to_dict()
            stale = {
                **previous, "status": "under_review", "evaluation_stale": True,
                "evaluation": invalid, "reported_metrics": {},
            }
            if Path(previous["candidate"]) == self.task.baseline:
                # Seed only declared outputs; the supplied baseline remains untouched.
                for name in self.task.outputs:
                    destination = output / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(Path(previous["candidate"]) / name, destination)
                stale.update(
                    candidate=str(output),
                    evaluation_path=self._shared_path(workspace / "evaluation.json"),
                )
            else:
                self._remember(stale)
            if previous is self.selection:
                self.selection = stale
            write_json(workspace / "evaluation.json", invalid)
            self._record(
                "evaluation_invalidated",
                experiment=number,
                attempt=attempt,
                kind=kind,
                history=self.history,
                selection=self.selection,
            )
        materials = self._materials()
        request, workspace = self._prepare(
            "worker",
            {
                "number": number,
                "attempt": attempt,
                "kind": kind,
                "question": question,
                "instruction": instruction,
                "parent": parent,
                "parent_kind": self._parent_kind(parent),
                "parent_output_directory": (
                    None
                    if parent is None  # The baseline itself has no parent.
                    else "/materials/baseline"
                    if parent == 0
                    else f"/work/worker_reviewer{parent}/output"
                ),
                "repair": repair,
                **({"review_path": self._shared_path(workspace / "review.json")} if repair else {}),
                "repair_round": repair_round,
                "evaluation": prior_evaluation,
                "evaluation_path": self._shared_path(workspace / "evaluation.json")
                if prior_evaluation is not None
                else None,
                "evaluation_stale": prior_evaluation is not None,
                "current_candidate": self._shared_path(output),
            },
            workspace=workspace,
        )
        return _Worker(
            number,
            instruction,
            workspace,
            request,
            materials,
            attempt,
            prior_evaluation,
            prior_fingerprint,
            previous.get("evaluation_execution") if previous else None,
        )

    def _work(self, job: _Worker) -> dict:
        if job.number in self.saved_workers:
            if self.gpu is not None:
                self.gpu.cancel_experiment(job.number, "worker result already submitted")
            self._record("worker_response_reused", experiment=job.number)
            return self.saved_workers.pop(job.number)
        with span(self.directory, "worker", experiment=job.number, attempt=job.attempt):
            tools: ToolHandlers = {"ask_planner": partial(self._answer_worker, job)}
            gpu = self.gpu
            if gpu is not None:
                tools.update(gpu.tools(job.number))
            submitted = False
            try:
                response = run_role(
                    self.agents, "worker", job.request, inputs=self.task.inputs,
                    materials=job.materials, workspace=job.workspace, experiment=job.number,
                    deadline=self.deadline, tools=tools,
                    extra_mounts=gpu.recovery_mounts(job.number) if gpu else (),
                    resource_note=gpu.resource_message() if gpu else "",
                    background_work=partial(gpu.has_active, job.number) if gpu else None,
                )
                submitted = True
            finally:
                # The cutoff coordinator cleans up GPU jobs for cancelled pipelines.
                if gpu is not None and not is_cancelled():
                    reason = "worker submitted result" if submitted else "worker stopped"
                    try:
                        gpu.cancel_experiment(job.number, reason)
                    except (OSError, RelayError):
                        check_cancelled()
                        raise
            emit(
                self.directory,
                "worker_submit",
                experiment=job.number,
                attempt=job.attempt,
                response=response,
            )
            return response

    def _answer_worker(self, job: _Worker, context: ToolContext, args: dict) -> dict:
        ticket = object()

        def release() -> None:
            with self._questions:
                self._question_queue.remove(ticket)
                self._questions.notify_all()

        with wake_on_cancel(self._questions), self._questions:
            self._question_queue.append(ticket)
            context.after_reply.callback(release)
            if not self._questions.wait_for(
                lambda: is_cancelled() or self._question_queue[0] is ticket,
                timeout=max(0, context.deadline - time.monotonic()),
            ):
                raise RelayError("Timed out waiting for the planner")
            check_cancelled()
        question = args["question"]
        self._record("worker_question", experiment=job.number, question=question)
        if not self.planner_lock.acquire(timeout=max(0, context.deadline - time.monotonic())):
            raise RelayError("Timed out waiting for the planner")
        try:
            check_cancelled()
            response = self._act(
                "planner",
                {
                    "mode": "answer_question",
                    "experiment": job.number,
                    "kind": job.request["kind"],
                    "instruction": job.instruction,
                    "parent": job.request["parent"],
                    "parent_output_directory": job.request["parent_output_directory"],
                    "question": question,
                },
                materials=self._materials(),
                experiment=job.number,
            )
        finally:
            self.planner_lock.release()
        answer = response["answer"]
        self._record("worker_answer", experiment=job.number, answer=answer)
        return {"answer": answer}

    def _verify_resume_evaluations(self) -> None:
        records = [*self.history, *([self.baseline] if self.baseline is not None else [])]
        for record in records:
            evaluation = record.get("evaluation", {})
            if record.get("status") != "accepted" or not evaluation.get("valid"):
                continue
            try:
                verify_evaluation(self.task, record)
            except (OSError, RelayError) as error:
                record["status"] = "not_accepted"
                record["delivery_error"] = str(error)

    def _score_submission(self, job: _Worker) -> dict:
        candidate = job.workspace / "output"
        kind = job.request["kind"]
        execution = None
        try:
            candidate.mkdir(exist_ok=True)
            fingerprint = evaluation_fingerprint(self.task, candidate)
        except (OSError, RelayError) as error:
            fingerprint = None
            evaluation = Evaluation(False, None, feedback=str(error)).to_dict()
        else:
            if (
                job.prior_evaluation is not None
                and job.prior_evaluation["valid"]
                and fingerprint == job.prior_fingerprint
            ):
                evaluation = job.prior_evaluation
                execution = job.prior_execution
                with span(
                    self.directory,
                    "scoring",
                    experiment=job.number,
                    attempt=job.attempt,
                    kind=kind,
                    reused=True,
                ) as end:
                    if execution is not None:
                        end["reused_from"] = execution
                    self._record(
                        "evaluation_reused", experiment=job.number, attempt=job.attempt, kind=kind,
                    )
            else:
                self._record(
                    "evaluating", experiment=job.number, attempt=job.attempt, kind=kind,
                    candidate=str(candidate.relative_to(self.directory)),
                )
                scored = self.evaluator.evaluate(candidate, experiment=job.number)
                evaluation, execution = scored.to_dict(), scored.execution
        evaluation_file = job.workspace / "evaluation.json"
        evaluation_path = self._shared_path(evaluation_file)
        write_json(evaluation_file, evaluation)
        return {
            "evaluation": evaluation,
            "evaluation_fingerprint": fingerprint,
            "evaluation_execution": execution,
            "reported_metrics": self.task.reported_metrics(evaluation["metrics"]),
            "evaluation_path": evaluation_path,
        }

    def _submission(self, job: _Worker, response: dict, repair_round: int) -> dict:
        study = job.request["kind"] == "study"
        output = job.workspace / "output"
        evaluation = {}
        if not study or (
            self.task.outputs and all((output / name).is_file() for name in self.task.outputs)
        ):
            evaluation = self._score_submission(job)
        elif job.prior_evaluation is not None:
            (job.workspace / "evaluation.json").unlink(missing_ok=True)
        return {
            **{key: job.request[key] for key in (
                "number", "attempt", "kind", "instruction", "parent", "parent_output_directory",
            )},
            "candidate": str(output),
            "summary": response["summary"],
            **evaluation,
            "repair_round": repair_round,
            **({
                "question": job.request["question"],
                "conclusion": response["conclusion"],
                "statement": response["statement"],
                "summary_path": self._shared_path(job.workspace / "worker-response.json"),
                "output_listing": self._output_listing(output),
            } if study else {}),
        }

    def _output_listing(self, output: Path, limit: int = 40) -> str:
        names = sorted(
            entry.name + ("/" if entry.is_dir() else "") for entry in output.iterdir()
        ) if output.is_dir() else []
        more = f", and {len(names) - limit} more" if len(names) > limit else ""
        return f"{self._shared_path(output)}: {', '.join(names[:limit])}{more}"

    def _review_result(
        self, result: dict, prior_findings: dict | None, *, trigger: str | None
    ) -> dict:
        candidate = Path(result["candidate"])
        return self._review(
            "result",
            {
                **(self._role_result(result) or {}),
                **({"evaluation": result["evaluation"]} if "evaluation" in result else {}),
                **(
                    {"baseline_evaluation_path": self.baseline["evaluation_path"]}
                    if self.baseline is not None
                    else {}
                ),
                "incremental": prior_findings is not None,
                "deferred": trigger in ("parent", "selection", "contribution"),
                "prior_findings": prior_findings,
                "current_candidate": self._shared_path(candidate),
            },
            self._materials(),
            experiment=result["number"],
            workspace=candidate.parent,
            trigger=trigger,
        )

    def _review_and_repair(
        self, result: dict, max_retries: int, *, prior_findings: dict | None = None,
        trigger: str | None = None,
    ) -> dict:
        while True:
            result = {**result, "status": "under_review"}
            self._remember(result)
            review = self._review_result(result, prior_findings, trigger=trigger)
            if time.monotonic() >= self.deadline:
                raise TimeoutError("Run time budget exhausted")
            result = {**result, "review": review}
            revise = review["verdict"] == "revise"
            repair_round = result["repair_round"]
            if not revise or repair_round == max_retries:
                accepted = not revise and (
                    result["kind"] == "study" or result["evaluation"]["valid"]
                )
                return {
                    **result, "status": "accepted" if accepted else "not_accepted",
                    **({"retries_exhausted": True} if revise else {}),
                }
            check_cancelled()
            self._remember(result, phase="reviewed")
            job = self._prepare_worker(
                result["number"], result["instruction"], parent=result["parent"],
                kind=result["kind"], question=result.get("question"),
                repair=review, previous=result, repair_round=repair_round + 1,
            )
            prior_findings = review
            submission = self._submission(job, self._work(job), repair_round + 1)
            if trigger in ("parent", "selection", "contribution"):
                submission.update(
                    review=review, score_before_review=result["score_before_review"]
                )
            result = submission

    @contextmanager
    def _preserve_parent_result(self, result: dict) -> Generator[None]:
        number = result["number"]
        attempt = self._attempts.get(number)
        workspace = Path(result["candidate"]).parent
        saved = {}
        for name in ("evaluation.json", "review.json", "worker-response.json"):
            path = workspace / name
            with suppress(OSError):
                saved[path] = path.read_bytes() if path.is_file() else None
        try:
            yield
        except ExperimentCancelled:
            if self._attempts.get(number) != attempt:
                self._cancel_gpu_for_stop(number)
                note = "Repair interrupted by deferred stop."
                with self.lock, suppress(OSError):
                    latest = next(item for item in self.history if item["number"] == number)
                    self.review_updates.append({
                        "number": number, "status": "not_accepted", "score_changed": False,
                        "selection": False, "feedback": note,
                    })
                    self._remember({**latest, "status": "not_accepted", "delivery_error": note})
            else:
                for path, content in saved.items():
                    with suppress(OSError):
                        if content is None:
                            path.unlink(missing_ok=True)
                        else:
                            path.write_bytes(content)
                with suppress(OSError):
                    self._remember(result)
            raise

    def _deferred_review(self, result: dict, *, trigger: str) -> dict:
        number = result["number"]
        score = result.get("score_before_review", result["evaluation"]["score"])
        with self.lock:
            self.running.add(number)
        preserve = (
            self._preserve_parent_result(result)
            if self.rolling and trigger == "parent" else nullcontext()
        )
        with preserve:
            with self.agents.assumption():
                if time.monotonic() >= self.deadline:
                    raise TimeoutError("Run time budget exhausted")
                try:
                    verify_evaluation(self.task, result)
                except (OSError, RelayError) as error:
                    result = {**result, "status": "not_accepted", "delivery_error": str(error)}
                else:
                    result = self._review_and_repair(
                        {**result, "score_before_review": score}, self.limits.max_worker_retries,
                        prior_findings=result.get("review"), trigger=trigger,
                    )
            with self.lock:
                check_cancelled()
                self.running.discard(number)
                self.review_updates.append({
                    "number": number, "status": result["status"],
                    "score_changed": result["evaluation"]["score"] != score,
                    "selection": number == self.requested_selection,
                    "feedback": result.get("delivery_error")
                    or result.get("review", {}).get("feedback"),
                })
                self._remember(result)
        return result

    def _remember(self, result: dict, *, phase: str | None = None) -> None:
        with self.lock:
            self.history = [item for item in self.history if item["number"] != result["number"]]
            self.history.append(result)
            self.history.sort(key=lambda item: item["number"])
            status: str = result["status"]
            default_phase = "reviewed" if status in {"accepted", "not_accepted"} else status
            self._record(phase or default_phase, latest=result, history=self.history)

    def _pipeline(self, job: _Worker, max_retries: int, *, review: bool = False) -> dict:
        emit(
            self.directory,
            "experiment_dispatch",
            experiment=job.number,
            attempt=job.attempt,
        )
        with self.agents.assumption(), span(self.directory, "assumption", experiment=job.number):
            result = self._submission(job, self._work(job), 0)
            trigger = (
                "study" if result["kind"] == "study"
                else "invalid_evaluation" if not result["evaluation"]["valid"] else None
            )
            if review or trigger is not None:
                result = self._review_and_repair(
                    result, max_retries, prior_findings=job.request.get("repair"), trigger=trigger,
                )
            else:
                result["status"] = "scored"
        with self.lock:
            check_cancelled()
            self.pending = [item for item in self.pending if item["number"] != job.number]
            self.running.discard(job.number)
            self._remember(result)
        return result

    @contextmanager
    def _worker_pool(self, width: int):
        pool = ThreadPoolExecutor(max_workers=width, thread_name_prefix="harness-worker")
        try:
            yield pool
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            # All execution layers must stop before joining blocked pipelines.
            try:
                self.evaluator.close()
            finally:
                try:
                    if self.gpu is not None:
                        self.gpu.close()
                finally:
                    try:
                        self.agents.close()
                    finally:
                        if self.guard is not None:
                            self.guard.close()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _completed(self, history: list[dict]) -> list[dict]:
        if not self.rolling:
            return history[self.notified :]
        return [item for item in history if item["number"] not in self.notified_experiments]

    def _finished_history(self) -> list[dict]:
        # A review that initiated another repair is not a finished experiment.
        pending = {item["number"] for item in self.pending}
        return [item for item in self.history if item["number"] not in pending]

    def _plan(self, *, deadline_notice: bool = False) -> bool:
        with self.planner_lock:
            with self.lock:
                history = self._finished_history()
                updates = list(self.review_updates)
                pending = bool(self.pending)
                remaining_calls = max(0, self.limits.model_calls - self.agents.model_calls)
                scheduling = (
                    {
                        "planner_mode": "rolling",
                        "planner_deferred_stop": self.deferred_stop,
                        "running_experiments": [
                            item for item in self.pending if item["number"] in self.running
                        ],
                        "queued_experiments": [
                            item for item in self.pending if item["number"] not in self.running
                        ],
                        "free_worker_slots": self.limits.max_workers - len(self.running),
                        "available_model_calls": min(
                            remaining_calls,
                            self.agents.available_model_calls,
                        ),
                    }
                    if self.rolling
                    else {}
                )
            completed = [self._completion(result) for result in self._completed(history)]
            experiments: list[dict] = []
            remaining = self.limits.candidates - self.admitted

            def validate_plan(proposal: dict) -> None:
                nonlocal experiments
                with self.lock:
                    experiments, selection = _parse_plan(
                        proposal, remaining,
                        self._finished_history() if proposal.get("stop") else history,
                        self.baseline, pending=self.rolling and pending,
                        unfinished={item["number"] for item in self.pending},
                    )
                    if selection is not None:
                        self.requested_selection = selection["number"]
                        self.deferred_stop = pending
                        if "contributions" in proposal:
                            self.state["contribution_claims"] = proposal["contributions"]
                        if self.deferred_stop:
                            self._record("stop_deferred", selection_number=self.requested_selection)

            with span(self.directory, "planning", next_experiment=self.admitted + 1) as end:
                proposal = self._act(
                    "planner",
                    {
                        "history": history,
                        "baseline": self.baseline,
                        "experiment_limit": self.limits.candidates,
                        "remaining_candidates": self.limits.candidates - self.admitted,
                        "remaining_wall_seconds": max(0, self.deadline - time.monotonic()),
                        **({"deadline_notice": True} if deadline_notice else {}),
                        "remaining_model_calls": remaining_calls,
                        "completed_experiments": completed,
                        "review_updates": updates,
                        **scheduling,
                    },
                    materials=self._materials(),
                    validate_plan=validate_plan,
                )
                end["experiments"] = list(
                    range(self.admitted + 1, self.admitted + len(experiments) + 1)
                )
                if not proposal["stop"] and not experiments:
                    end["wait"] = True
                    if text := proposal.get("wait_text"):
                        end["text"] = text
            with self.lock:
                self.notified = len(history)
                del self.review_updates[:len(updates)]
                if self.rolling:
                    self.notified_experiments.update(item["number"] for item in completed)
                if proposal["stop"]:
                    assert self.requested_selection is not None
                    self._record("planner_waiting" if self.deferred_stop else "selection_requested")
                    return not self.deferred_stop
                self.deferred_stop = False
                self.requested_selection = None
                self.state.pop("contribution_claims", None)
                for experiment in experiments:
                    self.admitted += 1
                    experiment["number"] = self.admitted
                self.pending.extend(experiments)
                self._record("admitted" if experiments else "planner_waiting")
            return False

    @staticmethod
    def _completion(result: dict) -> dict:
        view = {key: result[key] for key in (
            "number", "kind", "status", "parent", "parent_output_directory", "blocked_by",
            "question", "conclusion", "statement", "summary_path", "output_listing",
            "evaluation_path",
            "review", "retries_exhausted",
        ) if key in result}
        if result.get("kind") != "study" and "evaluation" in result:
            view["score"] = result["evaluation"]["score"]
        if "review" in result:
            view["implementation"] = result["review"].get("implementation")
            view["review_path"] = f"/work/worker_reviewer{result['number']}/review.json"
        return view

    def _research(self) -> None:
        while self.selection is None:
            if self.requested_selection is None or self.deferred_stop:
                if self.rolling:
                    self._rolling_research()
                else:
                    while not self._plan():
                        self._run_pending()
            number = self.requested_selection
            result = self.baseline if number == 0 else next(
                item for item in self.history if item["number"] == number
            )
            assert result is not None
            if result["status"] in {"scored", "under_review"}:
                result = self._deferred_review(result, trigger="selection")
            if time.monotonic() >= self.deadline:
                raise TimeoutError("Run time budget exhausted")
            self.requested_selection = None
            if result["status"] == "accepted":
                self.selection = result
                self._record("selected", selection=result, delivery_round=0)

    def _run_experiment(self, item: dict) -> dict:
        with self.lock:
            self.running.add(item["number"])
        job = self._prepare_worker(
            item["number"], item["instruction"], parent=item["parent"],
            kind=item["kind"], question=item.get("question"),
        )
        return self._pipeline(job, self.limits.max_worker_retries)

    def _dispatch_ready(
        self, pool: ThreadPoolExecutor, futures: dict[int, Future[dict]],
        cancellations: dict[int, Cancellation] | None = None,
    ) -> None:
        def submit(number: int, work: Callable[[], dict]) -> None:
            if cancellations is not None:
                scope = cancellations[number] = Cancellation()
                work = partial(scope.run, work)
            futures[number] = pool.submit(work)

        for number, future in list(futures.items()):
            if future.done():
                future.result()
                del futures[number]
                if cancellations is not None:
                    del cancellations[number]
        with self.lock:
            parents = {item["number"]: item for item in self.history}
            for item in list(self.pending):
                number = item["number"]
                if number in futures:
                    continue
                parent = parents.get(item["parent"]) if item["parent"] else None
                if parent is not None and parent["status"] == "not_accepted":
                    self.pending.remove(item)
                    self._remember({
                        **item, "status": "not_accepted", "blocked_by": parent["number"],
                    })
                elif parent is None or parent["status"] == "accepted":
                    submit(number, partial(self._run_experiment, item))
                elif parent["number"] not in futures:
                    submit(
                        parent["number"], partial(self._deferred_review, parent, trigger="parent"),
                    )

    def _cancel_gpu_for_stop(self, experiment: int) -> None:
        if self.gpu is None:
            return
        try:
            self.gpu.cancel_experiment(experiment, "deferred stop", retry_failed=False)
        except (OSError, RelayError) as error:
            emit(
                self.directory, "deferred_stop_gpu_cancel_failed", experiment=experiment,
                message=str(error),
            )

    def _finish_deferred_stop(
        self, futures: dict[int, Future[dict]], cancellations: dict[int, Cancellation],
    ) -> None:
        cancelled = set()
        for number, future in futures.items():
            # An in-flight parent review of the selection is still needed to select it.
            if number == self.requested_selection or future.done():
                continue
            if future.cancel():
                cancelled.add(number)
            else:
                cancellations[number].cancel()
        for number, future in futures.items():
            if number not in cancelled:
                try:
                    future.result()
                except ExperimentCancelled:
                    cancelled.add(number)
        # Parent reviews have futures too, but only pending experiments lack a result.
        pending = {item["number"]: item for item in self.pending}
        for number in sorted(pending):
            self._cancel_gpu_for_stop(number)
        with self.lock:
            running = self.running.copy()
            self.running.difference_update(cancelled | pending.keys())
            self.pending.clear()
            self.deferred_stop = False
            for number, item in sorted(pending.items()):
                started = number in running
                record = {key: item[key] for key in (
                    "number", "kind", "parent", "instruction", "question",
                ) if key in item}
                self._remember({**record, "status": "cancelled", "cancel_reason": "deferred_stop"})
                emit(
                    self.directory, "experiment_cancelled", experiment=number,
                    kind=item["kind"], started=started, reason="deferred_stop",
                )
            self._record("selection_requested")

    def _delivery_window_at(self) -> float:
        return self.deadline - self.state["effective_seconds"] * PLANNER_DEADLINE_FRACTION

    def _planner_notice_at(self) -> float | None:
        if (
            self.selection is not None
            or self.requested_selection is not None
            or self.deferred_stop
            or self.state.get("planner_deadline_notice_sent")
        ):
            return None
        return self._delivery_window_at()

    def _wait_for_work(
        self, futures: dict[int, Future[dict]], *, wake_at: float | None = None
    ) -> None:
        until = self.deadline if wake_at is None else wake_at
        if not wait(
            futures.values(), timeout=max(0, until - time.monotonic()),
            return_when=FIRST_COMPLETED,
        ).done and time.monotonic() >= self.deadline:
            raise TimeoutError("Run time budget exhausted")

    def _rolling_research(self) -> None:
        width = self.limits.max_workers
        self.agents.begin_worker_batch(width, rolling=True)
        with self._worker_pool(width) as pool:
            futures: dict[int, Future[dict]] = {}
            cancellations: dict[int, Cancellation] = {}
            while True:
                stop_at = (
                    self._delivery_window_at() if self.deferred_stop and self.pending else None
                )
                if stop_at is not None and time.monotonic() >= stop_at:
                    self._finish_deferred_stop(futures, cancellations)
                    break
                self._dispatch_ready(pool, futures, cancellations)
                notice_at = self._planner_notice_at()
                deadline_notice = notice_at is not None and time.monotonic() >= notice_at
                with self.lock:
                    plan = deadline_notice or not self.pending or (
                        not self.deferred_stop
                        and (self.review_updates or self._completed(self._finished_history()))
                    )
                    if deadline_notice:
                        self.state["planner_deadline_notice_sent"] = True
                if plan:
                    if self._plan(deadline_notice=deadline_notice):
                        break
                else:
                    wake_at = stop_at if stop_at is not None else notice_at
                    self._wait_for_work(futures, wake_at=wake_at)
        self.agents.begin_worker_batch(1)

    def _run_pending(self) -> None:
        if not self.pending:
            return
        width = min(self.limits.max_workers, len(self.pending))
        self.agents.begin_worker_batch(width)
        self._record(
            "parallel_workers", experiments=[item["number"] for item in self.pending],
            max_workers=width,
        )
        with self._worker_pool(width) as pool:
            futures: dict[int, Future[dict]] = {}
            while self.pending or futures:
                self._dispatch_ready(pool, futures)
                if futures:
                    self._wait_for_work(futures)
        self.agents.begin_worker_batch(1)

    def _assess_contributions(self, claims: list[dict], *, round_number: int = 0) -> dict:
        assert self.selection is not None
        return contributions.assess(
            self.directory,
            claims,
            history=lambda: self.history,
            baseline=self.selection if self.selection["number"] == 0 else self.baseline,
            selection=self.selection,
            execute=self.evaluator.assess_contributions,
            review=partial(self._deferred_review, trigger="contribution"),
            round_number=round_number,
        )

    def _finish(self) -> bool:
        assert self.selection is not None
        prior_findings = None
        for round_number in range(2):
            candidate = Path(self.selection["candidate"])
            staged = self.directory / "deliveries" / str(round_number)
            staged.parent.mkdir(exist_ok=True)
            self._record("generating_delivery")
            try:
                with span(
                    self.directory,
                    "delivery",
                    experiment=self.selection["number"],
                    attempt=round_number,
                ):
                    generation_materials = self.evaluator.deliver(
                        candidate, staged, experiment=self.selection["number"]
                    )
            except _ExecutionFailure as error:
                diagnostic = (
                    str(error)
                    if isinstance(error, _DeliveryOutputFailure)
                    else extract_python_traceback(error.stderr)
                )
                emit(
                    self.directory,
                    "delivery_generation_failed",
                    experiment=self.selection["number"],
                    attempt=self.selection["attempt"],
                    repair_round=round_number,
                    error_type=type(error).__name__,
                    error_summary=diagnostic,
                )
                review = {
                    "verdict": "revise",
                    "feedback": (
                        "Candidate execution failed during delivery generation. "
                        "You cannot access delivery inputs. Diagnose from the information below "
                        "and candidate code. Self-check on public data at a comparable scale.\n\n"
                        + diagnostic
                    ),
                }
            else:
                delivery_execution = {
                    "kind": "generated" if generation_materials else "copy",
                    "phase": "delivery",
                    "candidate": self._shared_path(candidate),
                    "outputs": list(self.task.delivery_outputs or self.task.outputs),
                    "completed": True,
                }
                if generation_materials:
                    delivery_execution["request"] = "/materials/generation_request/request.json"
                request = {
                    "selection": self.selection,
                    "history": self.history,
                    "evaluation_path": self.selection["evaluation_path"],
                    **(
                        {"baseline_evaluation_path": self.baseline["evaluation_path"]}
                        if self.baseline is not None
                        else {}
                    ),
                    "current_candidate": self._shared_path(candidate),
                    "repair_round": round_number,
                    "prior_findings": prior_findings,
                    "delivery_execution": delivery_execution,
                    **contributions.finish_fields(self.state),
                }
                finish_review = partial(
                    self._review,
                    "finish",
                    materials={**self._materials(), "delivery": staged, **generation_materials},
                    experiment=self.selection["number"],
                )
                review = finish_review(request)
                if "contributions" in request:
                    self._finish_contributions(request, review, finish_review)
            if review["verdict"] == "approve":
                self.state["goal_met"] = review.get(
                    "goal_met", self.selection["evaluation"]["passed"]
                )
                staged.rename(self.directory / "delivery")
                self._record("delivered", delivery="delivery", finish_review=review)
                return True
            if round_number:
                self._record("finish_unresolved", finish_review=review)
                return False
            prior_findings = review
            self._record("finish_repair_started", delivery_round=1)
            job = self._prepare_worker(
                self.selection["number"],
                self.selection["instruction"],
                parent=None if self.selection["number"] == 0 else self.selection["parent"],
                repair=review,
                previous=self.selection,
            )
            repaired = self._pipeline(job, max_retries=0, review=True)
            self.selection = repaired
            self._record("finish_repaired", selection=repaired)
            if repaired["status"] != "accepted":
                self._record("finish_repair_failed")
                return False
            reassessed = contributions.reassess(
                self.state.get("contributions", []),
                repaired["number"],
                assess=partial(self._assess_contributions, round_number=2),
            )
            if reassessed:
                self._record(
                    "contributions_reassessed", **reassessed, contributions_reviewed=False,
                )
        return False

    def _finish_contributions(
        self,
        request: dict,
        review: dict,
        finish_review: Callable[[dict], dict],
    ) -> None:
        declaration = self.task.contributions
        assert declaration is not None
        records = contributions.apply_finish(request["contributions"], review)
        self._record("contributions_reviewed", contributions=records, contributions_reviewed=True)
        if request["repair_round"] or self.agents.available_model_calls < 2:
            return
        corrected = contributions.correct(
            records,
            kinds=declaration.kinds,
            history=self.history,
            baseline=self.baseline,
            ask=partial(self._act, materials=self._materials()),
            assess=partial(self._assess_contributions, round_number=1),
        )
        if not corrected:
            return
        self._record("contributions_corrected", **corrected)
        records = corrected["contributions"]
        if contributions.pending_indices(records):
            try:
                wording_review = finish_review(
                    {
                        **request,
                        "history": self.history,
                        "prior_findings": review,
                        "contributions": records,
                        "contribution_correction": True,
                    }
                )
            except (RelayError, TimeoutError):
                return  # The delivery verdict stands even if the optional re-check does not finish.
            self._record(
                "contributions_reviewed",
                contributions=contributions.apply_finish(records, wording_review),
            )

    def run(self, *, resume: Resume | None = None) -> dict:
        self.directory.mkdir(parents=True, exist_ok=True)
        error: BaseException | None = None
        delivered = False
        try:
            if resume is not None:
                self._restore(resume)
                if not self.rolling:
                    self._run_pending()
            else:
                (self.directory / "work").mkdir(exist_ok=True)
                self._record("starting")
            if self.task.baseline is not None and resume is None:
                self._record("evaluating_baseline")
                evaluation = self.evaluator.evaluate(self.task.baseline, experiment=0)
                if not evaluation.valid:
                    raise RelayError("Configured baseline is not a valid candidate")
                write_json(
                    self.directory / "work" / "baseline-evaluation.json", evaluation.to_dict()
                )
                self.baseline = {
                    "number": 0,
                    "attempt": 0,
                    "instruction": "Preserve the supplied baseline method.",
                    "candidate": str(self.task.baseline),
                    "summary": "Supplied baseline",
                    "evaluation_path": "/work/baseline-evaluation.json",
                    "evaluation": evaluation.to_dict(),
                    "evaluation_execution": evaluation.execution,
                    "reported_metrics": self.task.reported_metrics(
                        evaluation.metrics, baseline=True
                    ),
                    "evaluation_fingerprint": evaluation_fingerprint(self.task, self.task.baseline),
                    "status": "accepted",
                }
            if self.selection is None:
                self._research()
            if self.selection is not None:
                if self.task.contributions is not None and "contributions" not in self.state:
                    self._record(
                        "contributions_assessed",
                        **self._assess_contributions(self.state["contribution_claims"]),
                    )
                    del self.state["contribution_claims"]
                delivered = self._finish()
            self.state.update(
                status="completed" if delivered else "incomplete",
                delivered=delivered,
                goal_met=bool(delivered and self.state.get("goal_met", False)),
            )
        except BaseException as failure:
            error = failure
            self.state.update(
                status="interrupted",
                delivered=delivered,
                goal_met=False,
                error={"type": type(failure).__name__, "message": str(failure)},
            )
            emit(self.directory, "run_interrupt", error=self.state["error"])
        finally:
            close_errors = []
            for resource in (self.gpu, self.agents, self.guard, self.evaluator):
                if resource is None:
                    continue
                try:
                    resource.close()
                except BaseException as failure:
                    close_errors.append(resource)
                    error = error or failure
                    self.state.update(status="interrupted", close_error=type(failure).__name__)
            if self.gpu is not None and close_errors == [self.gpu]:
                self.state["gpu_shutdown_pending"] = True
            self.state.update(
                shutdown_confirmed=not close_errors,
                selection=self.selection,
                baseline=self.baseline,
                history=self.history,
            )
            if self.state.get("close_error"):
                emit(
                    self.directory,
                    "run_interrupt",
                    error=self.state.get("error"),
                    close_error=self.state.get("close_error"),
                )
            self.state.update(contributions.result_fields(self.state))
            self._record("closed")
            # A failed continuation setup has not restored a resumable checkpoint.
            if resume is None or "continuation" in self.state:
                write_json(self.directory / "result.json", self.state)
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise error
        return self.state
