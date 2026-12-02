"""Offline runtime configuration and run planning."""

from __future__ import annotations

import math
import os
from pathlib import Path

from .. import providers
from ..common import RelayError
from .engine import Limits
from .gpu_config import TOOLS as GPU_TOOLS
from .gpu_config import gpu_plan, validate_gpu
from .pi_launch import descriptor_model, role_config, skill_mounts
from .task import Task, read_json

ROLES = ("planner", "worker", "experiment_reviewer", "finish_reviewer")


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
        for key in ("snapshot", "runtime_env", "node_modules"):
            if key not in settings and name is not None:
                continue
            raw = settings.get(key)
            if name is not None and key == "snapshot" and isinstance(raw, dict):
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
        label = f"roles.{role}.snapshot" if "snapshot" in override else "snapshot"
        descriptor = effective["snapshot"]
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
