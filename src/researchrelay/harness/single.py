"""Run one Pi session against the task's locked evaluator, with explicit selection."""

from __future__ import annotations

import shutil
import time
from functools import partial
from pathlib import Path

from ..common import RelayError
from ..memguard import MemoryGuard
from .agents import PiAgents, ToolContext
from .evaluator import EvaluatorRunner
from .events import emit, span
from .gpu import GPUJobs
from .role_messages import _evaluation, _task_blocks
from .task import Evaluation, Limits, Task, write_json

_DEADLINE_NOTICE = (
    "The run ends when the time is up; without a selected candidate nothing is delivered."
)
# All GPU jobs share one per-experiment allowance for the lifetime of the session.
_GPU_SCOPE = 1


class SingleAgentLoop:
    def __init__(
        self,
        task: Task,
        directory: Path,
        *,
        agents: PiAgents,
        evaluator: EvaluatorRunner,
        limits: Limits,
        deadline: float,
        guard: MemoryGuard | None = None,
        gpu: GPUJobs | None = None,
    ):
        self.task, self.directory = task, directory
        self.agents, self.evaluator, self.limits = agents, evaluator, limits
        self.deadline, self.guard, self.gpu = deadline, guard, gpu
        self.workspace = directory / "work" / "single"
        self.history: list[dict] = []
        self.selection: dict | None = None
        self.state: dict = {
            "task": task.name,
            "loop": "single",
            "status": "running",
            "original_seconds": limits.seconds,
            "effective_seconds": limits.seconds,
            "selection": None,
        }

    def _record(self, phase: str, *, experiment: int | None = None, **fields) -> None:
        self.state.update(
            phase=phase,
            history=self.history,
            admitted=len(self.history),
            model_calls=self.agents.model_calls,
            provider_quota=self.agents.provider_quota,
            elapsed_seconds=round(time.monotonic() - (self.deadline - self.limits.seconds), 3),
            **fields,
        )
        write_json(self.directory / "state.json", self.state)
        emit(
            self.directory, "phase_snapshot", phase=phase, **fields,
            **({"experiment": experiment} if experiment is not None else {}),
        )

    def _respond(self, context: ToolContext, args: dict) -> dict:
        response = args.get("response")
        if not isinstance(response, dict) or not isinstance(response.get("summary"), str):
            message = "Expected a summary string."
            emit(
                self.directory, "format_correction", role=context.role,
                instance=context.instance, experiment=context.experiment, issue=message,
            )
            return {"accepted": False, "message": message}
        choice = self.workspace / "final.txt"
        if choice.is_file() and not choice.is_symlink():
            value = choice.read_text().strip()
            for record in self.history:
                if str(record["number"]) == value and record["evaluation"]["valid"]:
                    self.selection = record
                    self._record("selected", selection=record)
                    return {
                        "accepted": True,
                        "message": f"Selected development candidate {record['number']}.",
                    }
            return {"accepted": False, "message": "final.txt must name a valid scored candidate."}
        if len(self.history) >= self.limits.candidates:
            return {
                "accepted": False,
                "message": "No score attempts left. Select a scored candidate in final.txt.",
            }

        number = len(self.history) + 1
        candidate = self.directory / "work" / f"candidate-{number}" / "output"
        candidate.mkdir(parents=True)
        emit(self.directory, "experiment_dispatch", experiment=number, attempt=0)
        emit(
            self.directory, "worker_submit", experiment=number, attempt=0, response=response,
        )
        self._record(
            "evaluating", experiment=number, candidate=str(candidate.relative_to(self.directory)),
        )
        # The agent keeps editing its own output; scoring and delivery use the snapshot.
        output = self.workspace / "output"
        try:
            if output.resolve() == output:
                for source in output.rglob("*"):
                    if source.is_file() and source.resolve() == source:
                        target = candidate / source.relative_to(output)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy(source, target)
        except OSError as error:
            scored = Evaluation(False, None, feedback=f"Could not snapshot output: {error}")
        else:
            try:
                scored = self.evaluator.evaluate(candidate, experiment=number)
            except RelayError:
                scored = Evaluation(
                    False, None, feedback="The locked evaluator did not return a result.",
                )
        evaluation = scored.to_dict()
        metrics = self.task.reported_metrics(scored.metrics)
        evaluation_file = candidate.parent / "evaluation.json"
        write_json(evaluation_file, evaluation)
        record = {
            "number": number,
            "attempt": 0,
            "kind": "candidate",
            "status": "scored",
            "summary": response["summary"],
            "candidate": str(candidate),
            "evaluation": evaluation,
            "evaluation_path": f"/work/{candidate.parent.name}/evaluation.json",
            "evaluation_execution": scored.execution,
            "reported_metrics": metrics,
        }
        self.history.append(record)
        self._record("scored", latest=record, experiment=number)
        feedback = _evaluation(
            evaluation | {"reported_metrics": metrics}, record["evaluation_path"],
        )
        return {
            "accepted": False,
            "message": f"Development candidate {number}: {feedback}\n"
            f"{self.limits.candidates - number} score requests left. {self._time_left()} "
            "Improve it or select in final.txt.",
        }

    def _time_left(self) -> str:
        return f"Run time left: {max(0, self.deadline - time.monotonic()) / 60:.0f} min."

    def _deadline_notice(self) -> str | None:
        if self.selection is not None:
            return None
        return f"{self._time_left()} {_DEADLINE_NOTICE}"

    def _research(self) -> None:
        request = {"mode": "single", "task": self.task.public_view("worker")}
        materials = {"baseline": self.task.baseline} if self.task.baseline is not None else {}

        def message(_initial: bool, _interrupted: bool, _previous: dict, resources: str) -> str:
            sections = [
                "You are running independently, with no planner or reviewer.",
                *_task_blocks("worker", request),
                "Starting source: supplied baseline at /materials/baseline." if materials else "",
                resources,
                self.gpu.resource_message() if self.gpu is not None else "CPU only.",
                f"Run budget: {self.limits.seconds / 60:.0f} min. {self._time_left()} "
                f"You have up to {self.limits.candidates} locked development score requests. "
                "Save the required files and supporting source in /work/single/output. "
                "Call respond with a short summary to score a snapshot. "
                "You will receive a numbered result and stay in the same session. "
                "To finish, write the number of a valid scored candidate to /work/single/final.txt "
                "and call respond again. Leave time for delivery. " + _DEADLINE_NOTICE,
            ]
            return "\n\n".join(filter(None, sections))

        gpu = self.gpu
        with span(self.directory, "worker"):
            provider_error = self.agents.act(
                "worker", request, inputs=self.task.inputs, materials=materials,
                workspace=self.workspace, deadline=self.deadline, experiment=None,
                message=message,
                follow_up=lambda _text: (
                    None if self.selection is not None
                    else "Use respond to score or select a candidate."
                ),
                tools={"respond": self._respond, **(gpu.tools(_GPU_SCOPE) if gpu else {})},
                background_work=partial(gpu.has_active, _GPU_SCOPE) if gpu else None,
                timed_message=(self.deadline - 0.10 * self.limits.seconds, self._deadline_notice),
            )
            if provider_error and self.selection is None:
                raise RelayError(provider_error)

    def run(self) -> dict:
        failure: BaseException | None = None
        delivered = False
        try:
            self._record("starting")
            self._research()
            if self.selection is not None:
                self._record("generating_delivery")
                staged = self.directory / "deliveries" / "0"
                number = self.selection["number"]
                with span(self.directory, "delivery", experiment=number, attempt=0):
                    self.evaluator.deliver(
                        Path(self.selection["candidate"]), staged, experiment=number,
                    )
                    staged.rename(self.directory / "delivery")
                delivered = True
                self._record("delivered", delivery="delivery")
            self.state["status"] = "completed" if delivered else "incomplete"
        except BaseException as error:
            failure = error
            self.state.update(
                status="interrupted", error={"type": type(error).__name__, "message": str(error)},
            )
            emit(self.directory, "run_interrupt", error=self.state["error"])
        finally:
            shutdown_confirmed = True
            for resource in (self.gpu, self.agents, self.guard, self.evaluator):
                if resource is not None:
                    try:
                        resource.close()
                    except BaseException as error:
                        shutdown_confirmed = False
                        failure = failure or error
                        self.state.update(status="interrupted", close_error=type(error).__name__)
            if not shutdown_confirmed:
                emit(
                    self.directory, "run_interrupt", error=self.state.get("error"),
                    close_error=self.state["close_error"],
                )
            self.state.update(delivered=delivered, shutdown_confirmed=shutdown_confirmed)
            self._record("closed")
            write_json(self.directory / "result.json", self.state)
        if isinstance(failure, (KeyboardInterrupt, SystemExit)):
            raise failure
        return self.state
