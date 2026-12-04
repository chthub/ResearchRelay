"""Generic task CLI. Check/prepare are offline; run needs explicit approval."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from pathlib import Path

from ..cli import operation_error
from ..common import RelayError
from ..deploy.freeze import add_command as add_freeze_command
from ..deploy.freeze import freeze, frozen_contract_root
from .engine import Harness
from .runtime import run_plan, runtime_config
from .task import Limits, Task, read_json, write_json


def positive_seconds(value: str) -> int:
    seconds = int(value)
    if seconds <= 0:
        raise argparse.ArgumentTypeError("extra seconds must be a positive integer")
    return seconds


def add_commands(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="harness_command", required=True)
    for name in ("check", "prepare", "run"):
        command = commands.add_parser(name)
        command.add_argument("--task", type=Path, required=True)
        command.add_argument("--runtime", type=Path, required=name != "check")
        if name in {"prepare", "run"}:
            command.add_argument("--resume-from", type=Path)
            command.add_argument("--extra-seconds", type=positive_seconds)
        if name == "run":
            command.add_argument("--out", type=Path, required=True)
            command.add_argument(
                "--loop", choices=("roles", "single"), default="roles",
                help="use planner, workers and reviewers (roles), or one agent (single)",
            )
            command.add_argument(
                "--approve", action="store_true", help="execute the explicitly approved run"
            )
    add_freeze_command(commands)
    audit = commands.add_parser("audit", help="read-only offline audit; no model/scorer calls")
    audit.add_argument("--run", type=Path, required=True)
    audit.add_argument("--plugin", action="append", default=[], help="Python module or .py file")
    audit.add_argument(
        "--plugin-options",
        type=json.loads,
        default={},
        help='JSON object keyed by plugin label, e.g. {"custom":{"window":20}}',
    )
    status = commands.add_parser("status")
    status.add_argument("--run", type=Path, required=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    add_commands(result)
    return result


def _check_task(task: Task, runtime_env: Path, cpus: int, seconds: float) -> dict:
    minimum = 1 if task.baseline is not None else 2
    if len(task.report_metrics) < minimum:
        raise RelayError("Declare at least two reported metrics in task.json (report_metrics)")
    scorer_calls = 0
    if task.baseline is not None:
        from .evaluator import EvaluatorRunner

        with tempfile.TemporaryDirectory(prefix="relay-check-") as directory:
            evaluator = EvaluatorRunner(
                task, Path(directory) / "evaluations", runtime_env=runtime_env, cpus=cpus,
                deadline=time.monotonic() + seconds,
            )
            try:
                baseline = evaluator.evaluate(task.baseline, experiment=0)
            finally:
                evaluator.close()
        if not baseline.valid:
            raise RelayError("Configured baseline is not a valid candidate")
        task.reported_metrics(baseline.metrics, baseline=True)
        scorer_calls = 1
    return {"task": task.name, "task_valid": True, "model_calls": 0, "scorer_calls": scorer_calls}


def dispatch(args: argparse.Namespace) -> dict:
    if args.harness_command == "freeze":
        return freeze(args)
    if args.harness_command == "audit":
        from .audit import run_audit

        return run_audit(args.run, args.plugin, args.plugin_options)
    if args.harness_command == "status":
        path = args.run / "result.json"
        return read_json(path if path.exists() else args.run / "state.json")
    task = Task.load(args.task, contract_root=frozen_contract_root(args.task))
    if args.harness_command == "check" and not args.runtime:
        return _check_task(task, Path(sys.prefix), 1, Limits().seconds)
    config, limits = runtime_config(args.runtime, check_allocation=args.harness_command == "run")
    library = config.get("gpu", {}).get("driver_library_dir")
    if library:
        directory = Path(library)
        if any(
            directory.is_relative_to(source) or source.is_relative_to(directory)
            for source in (*task.evaluator.private_inputs.values(), task.evaluator.directory)
        ):
            raise RelayError("GPU driver_library_dir must not overlap evaluator-only inputs")
    if args.harness_command == "check":
        return _check_task(task, Path(config["runtime_env"]), config["cpus"], limits.seconds)
    loop = getattr(args, "loop", "roles")
    resume = None
    extra_seconds = getattr(args, "extra_seconds", None)
    if extra_seconds is not None and not getattr(args, "resume_from", None):
        raise RelayError("--extra-seconds requires --resume-from")
    if getattr(args, "resume_from", None) is not None:
        if loop == "single":
            raise RelayError("--loop single does not support --resume-from")
        from .resume import load_resume

        resume = load_resume(
            args.resume_from, task, config, limits, extra_seconds=extra_seconds or 0
        )
    effective_seconds = resume.effective_seconds(limits) if resume else limits.seconds
    plan = run_plan(task, config, replace(limits, seconds=effective_seconds), loop=loop)
    if resume is not None:
        plan += resume.plan(limits)
    if args.harness_command == "prepare":
        return {"plan": plan}
    if not args.approve:
        raise RelayError(
            "Run needs --approve after confirming the task, models, account and budget"
        )
    directory = args.out.resolve()
    sources = [
        *task.inputs.values(),
        *task.evaluator.private_inputs.values(),
        *task.evaluator.delivery_inputs.values(),
        task.evaluator.directory,
    ]
    if task.baseline is not None:
        sources.append(task.baseline)
    if any(
        directory.is_relative_to(source) or source.is_relative_to(directory) for source in sources
    ):
        raise RelayError("Run directory must be separate from task/evaluator inputs")
    if directory.exists():
        raise RelayError("Choose a new output directory")
    if resume is not None and (
        directory.is_relative_to(resume.source) or resume.source.is_relative_to(directory)
    ):
        raise RelayError("Continuation directory must be separate from its source run")
    # Import the execution layer only after offline validation and explicit approval.
    from ..memguard import MemoryGuard
    from .agents import PiAgents
    from .evaluator import EvaluatorRunner
    from .events import emit
    from .gpu import GPUJobs
    from .single import SingleAgentLoop

    directory.mkdir(parents=True, mode=0o700)
    (directory / "run-plan.md").write_text(plan)
    print(plan, flush=True)
    write_json(directory / "runtime-config.json", config)
    write_json(directory / "evaluation-contract.json", task.evaluation_contract())
    deadline = time.monotonic() + effective_seconds - (resume.elapsed if resume else 0)
    runtime_env = Path(config["runtime_env"])

    def unowned_memory_event(event: dict) -> None:
        emit(
            directory, "memory_guard", **event, role=None, instance=None, experiment=None,
            delivered=False,
        )

    with ExitStack() as setup:
        guard = (
            MemoryGuard.start(on_unowned=unowned_memory_event)
            if config.get("memory_guard", True)
            else None
        )
        if guard is not None:
            setup.callback(guard.close)
        evaluator = EvaluatorRunner(
            task, directory / "evaluations", runtime_env=runtime_env, cpus=config["cpus"],
            deadline=deadline, guard=guard,
        )
        setup.callback(evaluator.close)
        gpu = GPUJobs(directory, config["gpu"], runtime_env) if "gpu" in config else None
        if gpu is not None:
            setup.callback(gpu.close)
        agents = PiAgents(
            directory / "agents",
            config=config,
            runtime_env=runtime_env,
            node_modules=Path(config["node_modules"]),
            cpus=config["cpus"],
            deadline=deadline,
            max_model_calls=limits.model_calls,
            used_model_calls=resume.model_calls if resume else 0,
            guard=guard,
        )
        setup.pop_all()
    write_json(directory / "task-view.json", task.public_view())
    loop_class = SingleAgentLoop if loop == "single" else Harness
    harness = loop_class(
        task, directory, agents=agents, evaluator=evaluator, limits=limits, deadline=deadline,
        guard=guard, gpu=gpu,
    )
    run = (
        harness.run if isinstance(harness, SingleAgentLoop) else partial(harness.run, resume=resume)
    )
    if threading.current_thread() is not threading.main_thread():
        return run()

    def terminate(_signum, _frame):
        raise KeyboardInterrupt("Run received SIGTERM")

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        return run()
    finally:
        signal.signal(signal.SIGTERM, previous)


def exit_code(args: argparse.Namespace, result: dict) -> int:
    if args.harness_command != "run":
        return 0
    return int(result.get("status") != "completed" or not result.get("shutdown_confirmed"))


def main() -> int:
    try:
        args = parser().parse_args()
        result = dispatch(args)
        print(
            result["plan"] if "plan" in result else json.dumps(result, ensure_ascii=False, indent=2)
        )
        return exit_code(args, result)
    except RelayError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError) as error:
        print(operation_error(error, stop_message="operation stopped"), file=sys.stderr)
        return 2
