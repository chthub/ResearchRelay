"""Generic task CLI. Check/prepare are offline; run needs explicit approval."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

from .. import providers
from ..cli import operation_error
from ..common import RelayError
from .engine import Harness, Limits
from .gpu_config import TOOLS as GPU_TOOLS
from .gpu_config import gpu_plan, validate_gpu
from .pi_launch import descriptor_model, role_config, skill_mounts
from .task import Task, read_json, write_json

ROLES = ("planner", "worker", "experiment_reviewer", "finish_reviewer")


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
                "--approve", action="store_true", help="execute the explicitly approved run"
            )
    from .freeze import add_command

    add_command(commands)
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


def runtime_config(path: Path, *, check_allocation: bool = True) -> tuple[dict, Limits]:
    path = path.resolve(strict=True)
    config = read_json(path)
    for key in ("provider", "model", "thinking"):
        if not isinstance(config.get(key), str) or not config[key]:
            raise RelayError(f"Runtime config requires {key}")
    providers.harness_provider("default", config)

    def absolute(raw: str) -> Path:
        return (path.parent / Path(raw).expanduser()).resolve()

    roles = config.get("roles", {})
    if not isinstance(roles, dict):
        raise RelayError(f"{path}: roles must be an object")
    for name, override in roles.items():
        if name not in ROLES:
            raise RelayError(f"{path}: unknown role roles.{name}")
        if not isinstance(override, dict):
            raise RelayError(f"{path}: roles.{name} must be an object")

    for name, settings in [(None, config), *roles.items()]:
        prefix = "" if name is None else f"roles.{name}."
        if "thinking" in settings and (
            not isinstance(settings["thinking"], str) or not settings["thinking"]
        ):
            raise RelayError(f"{path}: {prefix}thinking must be a nonempty string")
        for key in ("snapshot", "models", "runtime_env", "node_modules"):
            if key not in settings and (name is not None or key == "models"):
                continue
            raw = settings.get(key)
            if name is not None and key in {"snapshot", "models"} and isinstance(raw, dict):
                continue
            if not isinstance(raw, str) or not raw:
                raise RelayError(f"{path}: {prefix}{key} requires an explicit path")
            target = absolute(raw)
            settings[key] = str(target)
            if key == "runtime_env":
                python = target / "bin/python"
                if not python.is_file() or not os.access(python, os.X_OK):
                    raise RelayError(f"{path}: {prefix}{key} requires executable {python}")
            elif key == "node_modules" and not target.is_dir():
                raise RelayError(f"{path}: {prefix}{key} requires a directory: {target}")
        for key in ("default_tools", "skills"):
            if key not in settings:
                continue
            entries = settings[key]
            if not isinstance(entries, list) or any(
                not isinstance(v, str) or not v for v in entries
            ):
                raise RelayError(f"{path}: {prefix}{key} must be a list of nonempty strings")
            if key == "skills":
                settings[key] = [str(absolute(entry)) for entry in entries]
                try:
                    skill_mounts(settings)
                except RelayError as error:
                    raise RelayError(f"{path}: {prefix}{key}: {error}") from None
        if (web := settings.get("web_search_config")) is not None:
            if not isinstance(web, str) or not web:
                raise RelayError(f"{path}: {prefix}web_search_config must name a JSON file")
            target = absolute(web)
            try:
                read_json(target)
            except (OSError, ValueError, RelayError):
                raise RelayError(
                    f"{path}: {prefix}web_search_config must name a valid JSON object: {target}"
                ) from None
            settings["web_search_config"] = str(target)
        if name is not None and isinstance(settings.get("auth_file"), str):
            settings["auth_file"] = str(absolute(settings["auth_file"]))
    if "auth_file" in config:
        value = Path(config["auth_file"]).expanduser()
        config["auth_file"] = str((value if value.is_absolute() else path.parent / value).resolve())
    fallbacks = config.get("auth_fallbacks", [])
    if not isinstance(fallbacks, list) or any(not isinstance(p, str) or not p for p in fallbacks):
        raise RelayError("auth_fallbacks must be a list of auth file paths")
    if "auth_fallbacks" in config:
        config["auth_fallbacks"] = [
            str((path.parent / Path(p).expanduser()).resolve()) for p in fallbacks
        ]
    interval = config.get("quota_retry_seconds", 900)
    if type(interval) not in {int, float} or not math.isfinite(interval) or interval <= 0:
        raise RelayError("quota_retry_seconds must be finite and positive")
    seconds = config.get("seconds", 3600)
    if type(seconds) not in {int, float} or not math.isfinite(seconds) or seconds <= 0:
        raise RelayError("Runtime seconds must be finite and positive")
    limits = Limits(
        float(seconds),
        config.get("candidates", 10),
        config.get("model_calls", 200),
        config.setdefault("max_workers", 1),
        config.setdefault("max_worker_retries", 1),
        config.get("planner_mode", "batch"),
    )
    if limits.planner_mode not in ("batch", "rolling"):
        raise RelayError("planner_mode must be 'batch' or 'rolling'")
    if any(
        type(v) is not int or v < 1
        for v in (limits.candidates, limits.model_calls, limits.max_workers)
    ):
        raise RelayError("Candidate/model-call budgets and max_workers must be positive integers")
    if type(limits.max_worker_retries) is not int or limits.max_worker_retries < 0:
        raise RelayError("max_worker_retries must be a nonnegative integer")
    if type(config.setdefault("memory_guard", True)) is not bool:
        raise RelayError("memory_guard must be a boolean")
    cpus = config.setdefault("cpus", 1)
    if (
        type(cpus) is not int
        or cpus < 1
        or (check_allocation and cpus > len(os.sched_getaffinity(0)))
    ):
        raise RelayError("Runtime cpus exceeds the current allocation")
    if limits.max_workers > cpus:
        raise RelayError("max_workers cannot exceed the total CPU budget")
    if "gpu" in config:
        config["gpu"] = validate_gpu(config["gpu"], path.parent)
    descriptors: dict[str, dict] = {}
    for role in ROLES:
        effective = role_config(config, role)
        provider = providers.harness_provider(role, effective)
        override = roles.get(role, {})
        key = "snapshot" if "snapshot" in effective else "models"
        label = f"roles.{role}.{key}" if key in override else key
        descriptor = effective[key]
        try:
            if isinstance(descriptor, dict):
                models = descriptor
            else:
                if descriptor not in descriptors:
                    if Path(descriptor).name in {"auth.json", "models-store.json"}:
                        raise ValueError
                    descriptors[descriptor] = read_json(Path(descriptor))
                models = descriptors[descriptor]
            descriptor_model(models, effective)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            location = "" if isinstance(descriptor, dict) else f" at {descriptor}"
            raise RelayError(
                f"{path}: {label}{location} must be a valid model descriptor "
                f"for {effective['provider']}/{effective['model']}"
            ) from None
        provider.validate_role(role, effective)
    return config, limits


def run_plan(task: Task, config: dict, limits: Limits) -> str:
    rows = [
        f"# Run plan: {task.name}",
        "",
        "| Item | Configuration |",
        "|---|---|",
        f"| Budget | {limits.seconds:g}s; at most {limits.candidates} hypotheses/experiments; "
        f"{limits.model_calls} provider calls |",
        f"| CPU total | {config['cpus']} |",
        f"| Parallel assumption limit | {limits.max_workers}; disjoint CPU slots |",
        f"| Planner mode | {limits.planner_mode} |",
        f"| Worker repair retries | {limits.max_worker_retries} per assumption; "
        "initial attempt excluded |",
        "| Assumption resources | Shared by worker → evaluator → reviewer, including repairs |",
        f"| Memory guard | {config.get('memory_guard', True)}; shared job cgroup |",
        f"| Outputs | {', '.join(task.outputs)} |",
        f"| Delivery outputs | {', '.join(task.delivery_outputs or task.outputs)} |",
        f"| Baseline | {task.baseline or 'none'} |",
        "| Baseline policy | Fixed throughout the run |",
        "| Research workspace | /work shared read-only; own role folder writable |",
        "| Writable folders | planner: /work/planner; worker/reviewer N: "
        "/work/worker_reviewerN; final reviewer: /work/finish_reviewer |",
        "| Delivery selection | Planner explicitly selects experiment number; 0 selects baseline |",
    ]
    if "gpu" in config:
        rows.append(f"| GPU jobs | {gpu_plan(config['gpu'])} |")
    for name, source in task.inputs.items():
        rows.append(f"| Public input | {source} → /inputs/data/{name} |")
    for name, source in task.evaluator.private_inputs.items():
        rows.append(f"| Evaluator only | {source} → /inputs/private/{name} |")
    for name, source in task.evaluator.delivery_inputs.items():
        rows.append(f"| Final generation only | {source} → /inputs/data/{name} |")
    rows.append(f"| Scorer code only | {task.evaluator.directory} → /inputs/evaluator |")
    for role in ROLES:
        model = role_config(config, role)
        tool_names = model.get("default_tools", ["read", "write", "edit", "bash"])
        if role == "worker" and "gpu" in config:
            tool_names = [*tool_names, *GPU_TOOLS]
        tools = ", ".join(tool_names)
        account = (
            Path(model["auth_file"]).parent.name
            if model.get("auth_file")
            else "current profile (host proxy)"
        )
        fallbacks = (
            ", ".join(Path(p).parent.name for p in config.get("auth_fallbacks", [])) or "none"
        )
        extensions = (
            ", ".join(
                f"{item['mount']}/{item['load']}" if isinstance(item, dict) else str(item)
                for item in model.get("extensions", [])
            )
            or "none"
        )
        skills = ", ".join(model.get("skills", [])) or "none"
        communication = "; communication=ask_planner" if role == "worker" else ""
        rows.append(
            f"| {role} | {model['provider']}/{model['model']}; {model['thinking']}; "
            f"account={account}; auth_fallbacks={fallbacks}; "
            f"tools={tools}; extensions={extensions}; skills={skills}"
            f"{communication} |"
        )
    rows.extend(["", "No data hashing, scorer execution or model calls during prepare.", ""])
    return "\n".join(rows)


def dispatch(args: argparse.Namespace) -> dict:
    if args.harness_command == "freeze":
        from .freeze import freeze

        return freeze(args)
    if args.harness_command == "audit":
        from .audit import run_audit

        return run_audit(args.run, args.plugin, args.plugin_options)
    if args.harness_command == "status":
        path = args.run / "result.json"
        return read_json(path if path.exists() else args.run / "state.json")
    task = Task.load(args.task)
    if args.harness_command == "check" and not args.runtime:
        return {"task": task.name, "task_valid": True, "model_calls": 0, "scorer_calls": 0}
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
        return {"task": task.name, "task_valid": True, "model_calls": 0, "scorer_calls": 0}
    resume = None
    extra_seconds = getattr(args, "extra_seconds", None)
    if extra_seconds is not None and (
        type(extra_seconds) is not int
        or extra_seconds <= 0
        or not getattr(args, "resume_from", None)
    ):
        raise RelayError("--extra-seconds requires --resume-from and a positive integer")
    if getattr(args, "resume_from", None) is not None:
        from .resume import load_resume

        resume = load_resume(
            args.resume_from, task, config, limits, extra_seconds=extra_seconds or 0
        )
    effective_seconds = resume.effective_seconds(limits) if resume else limits.seconds
    plan = run_plan(task, config, replace(limits, seconds=effective_seconds))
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
    from .agents import PiAgents
    from .evaluator import EvaluatorRunner

    directory.mkdir(parents=True, mode=0o700)
    (directory / "run-plan.md").write_text(plan)
    print(plan, flush=True)
    write_json(directory / "runtime-config.json", config)
    write_json(directory / "evaluation-contract.json", task.evaluation_contract())
    deadline = time.monotonic() + effective_seconds - (resume.elapsed if resume else 0)
    evaluator = EvaluatorRunner(
        task,
        directory / "evaluations",
        runtime_env=Path(config["runtime_env"]),
        cpus=config["cpus"],
        deadline=deadline,
    )
    try:
        agents = PiAgents(
            directory / "agents",
            config=config,
            runtime_env=Path(config["runtime_env"]),
            node_modules=Path(config["node_modules"]),
            cpus=config["cpus"],
            deadline=deadline,
            max_model_calls=limits.model_calls,
            used_model_calls=resume.model_calls if resume else 0,
            evaluator=evaluator,
        )
    except BaseException:
        evaluator.close()
        raise
    write_json(directory / "task-view.json", task.public_view())
    harness = Harness(
        task, directory, agents=agents, evaluator=evaluator, limits=limits, deadline=deadline
    )
    if threading.current_thread() is not threading.main_thread():
        return harness.run(resume=resume)

    def terminate(_signum, _frame):
        raise KeyboardInterrupt("Run received SIGTERM")

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        return harness.run(resume=resume)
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
