"""An ordered workflow with bounded parallel assumption pipelines."""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, FIRST_EXCEPTION, Future, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from ..memguard import MemoryGuard
    from .gpu import GPUJobs
    from .resume import Resume
    from .task import Limits

from ..common import RelayError
from .evaluator import (
    _DeliveryOutputFailure,
    _ExecutionFailure,
    check_outputs,
    evaluation_fingerprint,
    extract_python_traceback,
    verify_evaluation,
)
from .events import emit, span
from .requests import response_path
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

    @property
    def gpu_shutdown_pending(self) -> bool: ...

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
        message: Callable[[bool, bool, str, bool], str],
        required: list[str],
        validate: Callable[[dict], None],
        correction: Callable[[Exception, list[str]], str],
        on_question: Callable[[str], str] | None = None,
    ) -> dict: ...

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
    on_question: Callable[[str], str] | None = None,
    validate_plan: Callable[[dict], None] | None = None,
) -> dict:
    """Supply the runner with the task's prompt and response rules for one role turn."""
    required = request.get("response_required", RESPONSE_FIELDS[role])

    def message(
        interrupted: bool, resume_worker: bool, worker_resources: str, gpu_enabled: bool,
    ) -> str:
        opening = (
            ""
            if interrupted
            else f"You are the {role}. Perform only this role, not the other roles "
            "described in the task. "
        )
        writable = request["response_path"].rsplit("/", 1)[0]
        readonly = "All" if role == "experiment_reviewer" else "Other"
        message = (
            opening + "Apply field updates from /materials/host/request.jsonl in order. "
            "Follow task.instructions and task.role_instruction for your role. "
            f"Your writable directory is {writable}. "
            f"{readonly} /work directories are read-only. "
            f"Write the final JSON object to {request['response_path']}. "
            "Required response fields: " + json.dumps(required)
        )
        if role == "worker":
            message += (
                " Reviewers inspect your saved check outputs and source without "
                "executing candidate code. Keep check scripts self-contained: do not read "
                "/materials/host/request.jsonl or your other private paths, which hold "
                "different content or do not exist in other sandboxes; copy the values "
                "they need into files in your writable directory."
                " Put check scripts and results in checks/ under your writable directory, "
                "outside output/. Keep task deliverables under output/."
            )
        if role == "planner" and request.get("mode") == "answer_question":
            message = (
                f"Experiment {request['experiment']}'s worker has asked one question. "
                "Read /materials/host/request.jsonl for its assignment and question. "
                "Answer only this current question; your complete answer will be returned "
                "to that specific worker as its ask_planner tool result. "
                'Do not submit experiments. Write {"answer": "your full reply"} '
                f"to {request['response_path']}. "
            )
        elif role == "planner":
            completed = request.get("completed_experiments", [])
            if completed:
                lines = []
                for item in completed:
                    number = item["number"]
                    lines.append(
                        f"Experiment {number} has finished execution, evaluation and "
                        f"review. Evaluation: {item['evaluation_path']}. "
                        f"Implementation: {item.get('implementation') or 'missing'}."
                    )
                    if item.get("retries_exhausted"):
                        lines.append("Its review still has unresolved repair findings.")
                lines.append(
                    "Read /materials/host/request.jsonl for the reviews "
                    "and results in completed_experiments, "
                    f"then write your decision to {request['response_path']}."
                )
                message = "\n".join(lines)
        if role == "experiment_reviewer":
            message = (
                "RESULT REVIEW ONLY, after worker execution and evaluation. "
                "Inspect request.current_candidate in the read-only experiment directory. "
                + message
            )
            if request.get("incremental"):
                message += (
                    " This is an incremental review of the same assumption. "
                    "Check prior_findings, the repaired files in the same folder and the "
                    "new evaluation. Keep earlier approvals for unaffected parts; "
                    "report unresolved findings or new defects caused by these changes."
                )
        if role == "finish_reviewer":
            if request.get("repair_round", 0):
                message = (
                    "A new delivery is ready after the previous implementation repair. "
                    "Recheck prior_findings against request.selection.candidate and "
                    "/materials/delivery using /materials/host/request.jsonl "
                    "with field updates applied in order. "
                    "Keep conclusions for unaffected parts. "
                )
            else:
                message = (
                    "The selected candidate's delivery is ready for final review. "
                    "Read /materials/host/request.jsonl, "
                    "request.selection.candidate and "
                    "/materials/delivery. "
                )
            message += (
                "Use the host's delivery_execution facts and generation materials when "
                f"checking the delivery phase. Write {request['response_path']} "
                "with verdict, "
                "feedback and a separate boolean goal_met."
            )
        if role == "worker":
            message += (
                ". Implement request.instruction and create every task.outputs file under "
                "request.output_directory before responding; "
                "do not submit planner experiments."
            )
        if role == "worker" and request.get("repair") and resume_worker:
            message = (
                f"Address the review findings in {request['workspace']}/review.json: "
                f"{request['repair'].get('feedback', '')}\n"
                f"The evaluation is at {request['evaluation_path']}; "
                "read request.evaluation from "
                "/materials/host/request.jsonl for the previous result. "
                f"Fix the implementation in the same {request['output_directory']} "
                "without changing the hypothesis. "
                f"When finished, write {request['response_path']} in the original "
                'response format: {"summary":"changed files, checks actually performed, '
                'unresolved assumptions"}.'
            )
        if interrupted:
            if gpu_enabled and role == "worker":
                message = (
                    "The run was interrupted. Background shell commands were terminated. "
                    "Use gpu_status to check any GPU jobs from this experiment. Check your "
                    "files for completeness before continuing the assignment.\n\n" + message
                )
            else:
                message = (
                    "The job was interrupted, and all background commands running at "
                    "the time were terminated; their results will not arrive. Check the "
                    "existing files in your working directory for completeness, then "
                    "continue the current "
                    "assignment.\n\n" + message
                )
        # A repair that reopens the worker's original session already has these facts.
        if worker_resources and not (request.get("repair") and resume_worker):
            message += "\n\n" + worker_resources
        return message

    def correction(error: Exception, required: list[str]) -> str:
        assignment = (
            f"planner answer to experiment {request['experiment']}'s worker"
            if request.get("mode") == "answer_question"
            else role
        )
        planning = role == "planner" and request.get("mode") != "answer_question"
        outputs = (
            ". "
            if planning or role == "experiment_reviewer"
            else " and complete any missing task outputs. "
        )
        boundary = (
            "You may submit experiments in your corrected planning response."
            if planning
            else "Do not start a new experiment or repeat the full review."
        )
        return (
            "FORMAT/OUTPUT CORRECTION ONLY for your current "
            f"{assignment} assignment. "
            f"Issue: {error}. Write or update {request['response_path']} "
            "with required "
            f"fields {json.dumps(required)}{outputs}"
            "Preserve existing valid conclusions and completed work; fix only this "
            f"reported issue. {boundary}"
        )

    def validate(value: dict) -> None:
        if role == "worker":
            outputs = request.get("task", {}).get("outputs", [])
            if outputs:
                check_outputs(workspace / "output", tuple(outputs))
        missing = [key for key in required if key not in value]
        if missing:
            raise ValueError("Response is missing required fields: " + ", ".join(missing))
        if role == "planner":
            if request.get("mode") == "answer_question":
                if not isinstance(value.get("answer"), str) or not value["answer"].strip():
                    raise ValueError("Planner must write a nonempty answer")
            elif validate_plan is not None:
                validate_plan(value)
            else:
                pending = bool(
                    request.get("running_experiments") or request.get("queued_experiments")
                )
                _parse_plan(
                    value, request.get("remaining_candidates"), request.get("history", []),
                    request.get("baseline"), pending=pending, select="history" in request,
                )
        elif role == "worker":
            validate_worker_response(value)
        else:
            validate_review(value, finish=role == "finish_reviewer")

    return agents.act(
        role, request, inputs=inputs, materials=materials, workspace=workspace,
        deadline=deadline, on_question=on_question, experiment=experiment,
        message=message, required=required, validate=validate, correction=correction,
    )


def _parse_plan(
    proposal: dict, remaining: int | None, history: list[dict], baseline: dict | None,
    *, pending: bool, select: bool = True,
) -> tuple[list[dict], dict | None]:
    experiments = parse_experiments(
        proposal, remaining, submitted={item["number"] for item in history}, allow_empty=pending,
    )
    selection = (
        selected_result(proposal, baseline, history)
        if select and proposal["stop"] and not pending
        else None
    )
    return experiments, selection


class Evaluations(Protocol):
    def evaluate(self, candidate: Path, *, experiment: int) -> Evaluation: ...
    def deliver(
        self, candidate: Path, destination: Path, *, experiment: int
    ) -> dict[str, Path]: ...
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

    def _record(self, phase: str, **fields) -> None:
        with self.lock:
            self.state.update(
                phase=phase,
                model_calls=self.agents.model_calls,
                admitted=self.admitted,
                planner_notified=self.notified,
                pending_experiments=list(self.pending),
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
        # Rebase only host candidate paths; leave the source checkpoint untouched.
        history = []
        for item in restored["history"]:
            record = dict(item)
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
        self.pending = list(resume.pending)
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
        self._attempts = {item["number"]: item["attempt"] + 1 for item in self.history}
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

    @staticmethod
    def _compact(value, details: str | None = None):
        if isinstance(value, list):
            if len(value) > 16:
                return {"items": len(value), "details": details}
            return [Harness._compact(item, details) for item in value]
        if isinstance(value, dict):
            return {key: Harness._compact(item, details) for key, item in value.items()}
        return value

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
                "instruction",
                "parent",
                "parent_output_directory",
                "summary",
                "evaluation_path",
                "review",
                "accepted",
                "repair_round",
                "attempt",
                "retries_exhausted",
                "evaluation_stale",
                "delivery_error",
            )
            if key in result
        }
        if "evaluation" in result:
            view["evaluation"] = self._compact(result["evaluation"], result.get("evaluation_path"))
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
            for key in ("baseline", "selection"):
                if key in request:
                    request[key] = self._role_result(request[key])
            if "evaluation" in request:
                request["evaluation"] = self._compact(
                    request["evaluation"], request.get("evaluation_path")
                )
            public_workspace = self._shared_path(workspace)
            request = {
                "task": self.task.public_view(role),
                **request,
                "workspace": public_workspace,
                "output_directory": public_workspace + "/output",
                "response_path": response_path(role, public_workspace),
            }
            if "execution_contract" in request["task"]:
                request["task"]["execution_contract"]["output_directory"] = request[
                    "output_directory"
                ]
            request["response_required"] = (
                ["answer"]
                if role == "planner" and request.get("mode") == "answer_question"
                else list(RESPONSE_FIELDS[role])
            )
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
    ) -> dict:
        request, workspace = self._prepare(role, request, workspace=workspace)

        def call() -> dict:
            return run_role(
                self.agents, role, request, inputs=self.task.inputs,
                materials=materials or {}, workspace=workspace, deadline=self.deadline,
                experiment=experiment, validate_plan=validate_plan,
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
    ) -> dict:
        role = "finish_reviewer" if scope == "finish" else "experiment_reviewer"
        result = self._act(
            role, {"scope": scope, **request}, materials=materials, workspace=workspace,
            experiment=experiment,
        )
        workspace = workspace or self.directory / "work" / role
        write_json(workspace / ("review.json" if scope == "result" else "response.json"), result)
        return result

    def _materials(self) -> dict[str, Path]:
        return {"baseline": self.task.baseline} if self.task.baseline is not None else {}

    def _prepare_worker(
        self,
        number: int,
        instruction: str,
        *,
        parent: int | None,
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
        write_text(workspace / "task.md", instruction + "\n")
        if repair is not None:
            write_json(workspace / "review.json", repair)
        prior_evaluation = previous["evaluation"] if previous else None
        prior_fingerprint = previous.get("evaluation_fingerprint") if previous else None
        if previous is not None:
            invalid = Evaluation(
                False,
                None,
                metrics={"evaluation_stale": True},
                feedback="Candidate modification started; evaluation stale.",
            ).to_dict()
            if Path(previous["candidate"]) == self.task.baseline:
                # Seed only declared outputs; the supplied baseline remains untouched.
                for name in self.task.outputs:
                    destination = output / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(Path(previous["candidate"]) / name, destination)
                if previous is self.selection:
                    self.selection = {
                        **previous,
                        "candidate": str(output),
                        "evaluation_path": self._shared_path(workspace / "evaluation.json"),
                        "evaluation": invalid,
                        "accepted": False,
                        "evaluation_stale": True,
                    }
            else:
                with self.lock:
                    previous.update(accepted=False, evaluation_stale=True, evaluation=invalid)
            write_json(workspace / "evaluation.json", invalid)
            self._record(
                "evaluation_invalidated",
                experiment=number,
                attempt=attempt,
                history=self.history,
                selection=self.selection,
            )
        materials = self._materials()
        request, workspace = self._prepare(
            "worker",
            {
                "number": number,
                "attempt": attempt,
                "instruction": instruction,
                "parent": parent,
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
                if previous
                else None,
                "evaluation_stale": previous is not None,
                "current_candidate": self._shared_path(output),
                "question_path": self._shared_path(workspace / "question.md"),
                "reply_path": f"/work/planner/worker{number}_reply.md",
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
        )

    def _work(self, job: _Worker) -> dict:
        if job.number in self.saved_workers:
            if self.gpu is not None:
                self.gpu.cancel_experiment(job.number, "worker result already submitted")
            self._record("worker_response_reused", experiment=job.number)
            return self.saved_workers.pop(job.number)
        with span(self.directory, "worker", experiment=job.number, attempt=job.attempt):
            response = run_role(
                self.agents,
                "worker",
                job.request,
                inputs=self.task.inputs,
                materials=job.materials,
                workspace=job.workspace,
                experiment=job.number,
                deadline=self.deadline,
                on_question=lambda text: self._answer_worker(job, text),
            )
            emit(
                self.directory,
                "worker_submit",
                experiment=job.number,
                attempt=job.attempt,
                response=response,
            )
            return response

    def _answer_worker(self, job: _Worker, question: str) -> str:
        write_text(job.workspace / "question.md", question + "\n")
        reply = self.directory / "work" / "planner" / f"worker{job.number}_reply.md"
        self._record("worker_question", experiment=job.number, question=question)
        with self.planner_lock:
            response = self._act(
                "planner",
                {
                    "mode": "answer_question",
                    "experiment": job.number,
                    "instruction": job.instruction,
                    "parent": job.request["parent"],
                    "parent_output_directory": job.request["parent_output_directory"],
                    "question": question,
                    "question_path": self._shared_path(job.workspace / "question.md"),
                    "reply_path": self._shared_path(reply),
                },
                materials=self._materials(),
                experiment=job.number,
            )
        answer = response["answer"]
        write_text(reply, answer + "\n")
        self._record("worker_answer", experiment=job.number, answer=answer)
        return answer

    def _verify_resume_evaluations(self) -> None:
        records = [*self.history, *([self.baseline] if self.baseline is not None else [])]
        for record in records:
            evaluation = record.get("evaluation", {})
            if not evaluation.get("valid"):
                continue
            try:
                verify_evaluation(self.task, record)
            except (OSError, RelayError) as error:
                record["accepted"] = False
                record["delivery_error"] = str(error)

    def _assess(
        self,
        job: _Worker,
        response: dict,
        *,
        repair_round: int,
        prior_findings: dict | None,
    ) -> dict:
        candidate = job.workspace / "output"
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
                with span(
                    self.directory,
                    "scoring",
                    experiment=job.number,
                    attempt=job.attempt,
                    reused=True,
                ):
                    self._record("evaluation_reused", experiment=job.number, attempt=job.attempt)
            else:
                self._record("evaluating", candidate=str(candidate.relative_to(self.directory)))
                evaluation = self.evaluator.evaluate(candidate, experiment=job.number).to_dict()
        evaluation_file = job.workspace / "evaluation.json"
        evaluation_path = self._shared_path(evaluation_file)
        write_json(evaluation_file, evaluation)
        review = self._review(
            "result",
            {
                "number": job.number,
                "attempt": job.attempt,
                "instruction": job.instruction,
                "parent": job.request["parent"],
                "parent_output_directory": job.request["parent_output_directory"],
                "summary": response["summary"],
                "evaluation": evaluation,
                "evaluation_path": evaluation_path,
                **(
                    {"baseline_evaluation_path": self.baseline["evaluation_path"]}
                    if self.baseline is not None
                    else {}
                ),
                "incremental": prior_findings is not None,
                "repair_round": repair_round,
                "prior_findings": prior_findings,
                "current_candidate": self._shared_path(candidate),
            },
            job.materials,
            experiment=job.number,
            workspace=job.workspace,
        )
        return {
            "number": job.number,
            "attempt": job.attempt,
            "instruction": job.instruction,
            "parent": job.request["parent"],
            "parent_output_directory": job.request["parent_output_directory"],
            "candidate": str(candidate),
            "summary": response["summary"],
            "evaluation": evaluation,
            "evaluation_fingerprint": fingerprint,
            "evaluation_path": evaluation_path,
            "review": review,
            "repair_round": repair_round,
            "accepted": evaluation["valid"] and review["verdict"] == "approve",
        }

    def _remember(self, result: dict) -> None:
        with self.lock:
            self.history = [item for item in self.history if item["number"] != result["number"]]
            self.history.append(result)
            self.history.sort(key=lambda item: item["number"])
            self._record("reviewed", latest=result, history=self.history)

    def _pipeline(self, job: _Worker, max_retries: int) -> dict:
        prior_findings = job.request.get("repair")
        emit(
            self.directory,
            "experiment_dispatch",
            experiment=job.number,
            attempt=job.attempt,
        )
        with self.agents.assumption(), span(self.directory, "assumption", experiment=job.number):
            for repair_round in range(max_retries + 1):
                result = self._assess(
                    job,
                    self._work(job),
                    repair_round=repair_round,
                    prior_findings=prior_findings,
                )
                revise = result["review"]["verdict"] == "revise"
                if revise and repair_round == max_retries:
                    result["retries_exhausted"] = True
                terminal = not revise or repair_round == max_retries
                if terminal:
                    break
                self._remember(result)
                prior_findings = result["review"]
                job = self._prepare_worker(
                    job.number,
                    job.instruction,
                    parent=result["parent"],
                    repair=prior_findings,
                    previous=result,
                    repair_round=repair_round + 1,
                )
            else:
                raise AssertionError("A pipeline must complete at least one attempt")
        with self.lock:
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
            # Both execution layers must stop before joining pipelines blocked in either one.
            try:
                self.evaluator.close()
            finally:
                try:
                    self.agents.close()
                finally:
                    if self.guard is not None:
                        self.guard.close()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _parallel(self, jobs: list[_Worker], *, max_retries: int | None = None) -> list[dict]:
        width = min(self.limits.max_workers, len(jobs))
        self.agents.begin_worker_batch(width)
        self._record(
            "parallel_workers", experiments=[job.number for job in jobs], max_workers=width
        )
        retries = self.limits.max_worker_retries if max_retries is None else max_retries
        with self._worker_pool(width) as pool:
            futures = [pool.submit(self._pipeline, job, retries) for job in jobs]
            done, _ = wait(futures, return_when=FIRST_EXCEPTION)
            for future in futures:
                if future in done and future.exception() is not None:
                    future.result()
            # Return in submission order; history is kept sorted as pipelines finish.
            results = [future.result() for future in futures]
        self.agents.begin_worker_batch(1)
        return results

    def _completed(self, history: list[dict]) -> list[dict]:
        if not self.rolling:
            return history[self.notified :]
        return [item for item in history if item["number"] not in self.notified_experiments]

    def _finished_history(self) -> list[dict]:
        # A review that initiated another repair is not a finished experiment.
        pending = {item["number"] for item in self.pending}
        return [item for item in self.history if item["number"] not in pending]

    def _plan(self) -> bool:
        with self.planner_lock:
            with self.lock:
                history = self._finished_history() if self.rolling else self.history
                pending = bool(self.pending)
                remaining_calls = max(0, self.limits.model_calls - self.agents.model_calls)
                scheduling = (
                    {
                        "planner_mode": "rolling",
                        "running_experiments": [
                            item for item in self.pending if item["number"] in self.running
                        ],
                        "queued_experiments": [
                            item for item in self.pending if item["number"] not in self.running
                        ],
                        "free_worker_slots": self.limits.max_workers - len(self.running),
                        "remaining_wall_seconds": max(0, self.deadline - time.monotonic()),
                        "remaining_model_calls": remaining_calls,
                        "available_model_calls": min(
                            remaining_calls,
                            self.agents.available_model_calls,
                        ),
                    }
                    if self.rolling
                    else {}
                )
            completed = [
                {
                    "number": result["number"],
                    "parent": result["parent"],
                    "parent_output_directory": result["parent_output_directory"],
                    "score": result["evaluation"]["score"],
                    "evaluation_path": result["evaluation_path"],
                    "review_path": f"/work/worker_reviewer{result['number']}/review.json",
                    "review": result["review"],
                    "implementation": result["review"].get("implementation"),
                    "accepted": result["accepted"],
                    **({"retries_exhausted": True} if result.get("retries_exhausted") else {}),
                }
                for result in self._completed(history)
            ]
            experiments: list[dict] = []
            selection: dict | None = None
            remaining = self.limits.candidates - self.admitted

            def validate_plan(proposal: dict) -> None:
                nonlocal experiments, selection
                experiments, selection = _parse_plan(
                    proposal, remaining, history, self.baseline, pending=self.rolling and pending,
                )

            with span(self.directory, "planning", next_experiment=self.admitted + 1) as end:
                proposal = self._act(
                    "planner",
                    {
                        "history": history,
                        "baseline": self.baseline,
                        "experiment_limit": self.limits.candidates,
                        "remaining_candidates": self.limits.candidates - self.admitted,
                        "completed_experiments": completed,
                        **scheduling,
                    },
                    materials=self._materials(),
                    validate_plan=validate_plan,
                )
                end["experiments"] = list(
                    range(self.admitted + 1, self.admitted + len(experiments) + 1)
                )
            with self.lock:
                self.notified = len(history)
                if self.rolling:
                    self.notified_experiments.update(item["number"] for item in completed)
                self.deferred_stop = proposal["stop"] and pending
                if proposal["stop"] and not pending:
                    self.selection = selection
                    self._record("selected", selection=self.selection, delivery_round=0)
                    return True
                for experiment in experiments:
                    self.admitted += 1
                    experiment["number"] = self.admitted
                self.pending.extend(experiments)
                self._record("admitted" if experiments else "planner_waiting")
            return False

    def _research(self) -> None:
        if self.rolling:
            self._rolling_research()
        else:
            while not self._plan():
                self._run_pending()

    def _run_rolling_experiment(self, item: dict) -> dict:
        with self.lock:
            self.running.add(item["number"])
        job = self._prepare_worker(item["number"], item["instruction"], parent=item["parent"])
        return self._pipeline(job, self.limits.max_worker_retries)

    def _rolling_research(self) -> None:
        width = self.limits.max_workers
        self.agents.begin_worker_batch(width, rolling=True)
        with self._worker_pool(width) as pool:
            futures: dict[int, Future[dict]] = {}
            while True:
                for number, future in list(futures.items()):
                    if future.done():
                        future.result()
                        del futures[number]
                with self.lock:
                    queued = [item for item in self.pending if item["number"] not in futures]
                    plan = not self.pending or (
                        not self.deferred_stop and bool(self._completed(self._finished_history()))
                    )
                for item in queued:
                    futures[item["number"]] = pool.submit(self._run_rolling_experiment, item)
                if plan:
                    if self._plan():
                        break
                elif not wait(
                    futures.values(),
                    timeout=max(0, self.deadline - time.monotonic()),
                    return_when=FIRST_COMPLETED,
                ).done:
                    raise TimeoutError("Run time budget exhausted")
        self.agents.begin_worker_batch(1)

    def _run_pending(self) -> None:
        jobs = [
            self._prepare_worker(item["number"], item["instruction"], parent=item["parent"])
            for item in self.pending
        ]
        if jobs:
            self._parallel(jobs)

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
                review = self._review(
                    "finish",
                    {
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
                    },
                    {
                        **self._materials(),
                        "delivery": staged,
                        **generation_materials,
                    },
                    experiment=self.selection["number"],
                )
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
            repaired = self._parallel([job], max_retries=0)[0]
            self.selection = repaired
            self._record("finish_repaired", selection=repaired)
            if not repaired["accepted"]:
                self._record("finish_repair_failed")
                return False
        return False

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
                    "evaluation_fingerprint": evaluation_fingerprint(self.task, self.task.baseline),
                    "accepted": True,
                }
            if self.selection is None:
                self._research()
            if self.selection is not None:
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
            for resource in (self.agents, self.guard, self.evaluator):
                if resource is None:
                    continue
                try:
                    resource.close()
                except BaseException as failure:
                    close_errors.append(resource)
                    error = error or failure
                    self.state.update(status="interrupted", close_error=type(failure).__name__)
            if close_errors == [self.agents] and self.agents.gpu_shutdown_pending:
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
            self._record("closed")
            # A failed continuation setup has not restored a resumable checkpoint.
            if resume is None or "continuation" in self.state:
                write_json(self.directory / "result.json", self.state)
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise error
        return self.state
