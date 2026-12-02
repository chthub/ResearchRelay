"""Offline package assembly. Task semantics and deployment templates stay outside the engine.

A deployment template directory holds a launch script template and template.json:
``script`` (template file), ``output`` (package script name), ``launcher`` (launcher copied
into the package as launch.py, relative to the template directory; default launch.py),
``settings`` (deployment defaults), ``required`` (settings that must be nonempty), ``checks``
([name, argv] pairs run before sealing) and ``submit`` (the command printed for the user).
``@FIELD@`` is replaced by a deployment setting and ``@FIELD_Q@`` by its shell-quoted form;
``@SCRIPT@`` names the package script. examples/slurm is the Slurm template and
examples/local runs on the current machine without a scheduler.
"""

from __future__ import annotations

import argparse
import copy
import io
import os
import re
import shlex
import shutil
import subprocess
import tarfile
from collections.abc import Iterator
from pathlib import Path

from ..common import RelayError
from .pi_launch import descriptor_model, resource_path, role_config
from .task import INPUT_NAME, Task, check_evaluator_inputs, read_json, write_json


def add_command(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser("freeze", help="prepare/validate/seal a package; never submit")
    parser.add_argument("--task", type=Path, help="task.json; defaults to --reuse/task/task.json")
    parser.add_argument("--runtime", type=Path, help="runtime JSON; defaults to --reuse")
    parser.add_argument(
        "--reuse", type=Path, help="inherit task, runtime, snapshots and Slurm settings"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--include-untracked", type=Path, action="append", default=[])
    parser.add_argument("--baseline", type=Path, help="explicit baseline directory override")
    parser.add_argument("--set", action="append", default=[], metavar="FIELD=JSON")
    parser.add_argument("--deployment", type=Path, help="deployment JSON overrides")
    parser.add_argument(
        "--template-dir",
        type=Path,
        help="deployment template directory; default examples/slurm, examples/local runs "
        "without a scheduler",
    )
    parser.add_argument("--python", type=Path, help="host project Python (never experiment Python)")
    for field in (
        "account",
        "partition",
        "mem",
        "time",
        "job-name",
        "log-dir",
        "output-root",
        "run-prefix",
    ):
        parser.add_argument(f"--{field}")
    parser.add_argument("--cpus", type=int, help="deployment CPUs and runtime CPU budget")


def relocate(value: object, old: Path, new: Path) -> object:
    if isinstance(value, str):
        return value.replace(str(old), str(new))
    if isinstance(value, dict):
        return {key: relocate(item, old, new) for key, item in value.items()}
    if isinstance(value, list):
        return [relocate(item, old, new) for item in value]
    return value


def differences(old: object, new: object, prefix: str = "") -> list[dict]:
    if isinstance(old, dict) and isinstance(new, dict):
        result = []
        for key in sorted(old.keys() | new.keys()):
            result.extend(differences(old.get(key), new.get(key), f"{prefix}.{key}".strip(".")))
        return result
    return [] if old == new else [{"field": prefix, "old": old, "new": new}]


def overrides(config: dict, values: list[str]) -> None:
    for value in values:
        field, separator, raw = value.partition("=")
        if not separator or not field or any(not part for part in field.split(".")):
            raise RelayError("--set requires dotted.field=JSON")
        import json

        target = config
        parts = field.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = json.loads(raw)


def export_source(
    repo: Path,
    commit: str,
    out: Path,
    allow_dirty: bool,
    untracked: list[Path],
    *,
    exact_commit: bool = False,
) -> str:
    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "-C", str(repo), *args])

    status = git("status", "--porcelain")
    if status and not allow_dirty and not exact_commit:
        raise RelayError("Worktree has uncommitted/untracked changes; commit or use --allow-dirty")
    if untracked and not allow_dirty:
        raise RelayError("--include-untracked requires --allow-dirty")
    head = git("rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    out.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", head))) as archive:
        archive.extractall(out, filter="data")
    patch = git("diff", "--binary", head) if allow_dirty else b""
    for item in untracked:
        item = item if item.is_absolute() else repo / item
        relative = item.resolve().relative_to(repo.resolve())
        if git("ls-files", "--", str(relative)):
            raise RelayError("--include-untracked accepts only untracked regular files")
        if not item.is_file() or item.is_symlink():
            raise RelayError("--include-untracked accepts regular files only")
        # git's binary diff is replayable, unlike a copied file absent from source.patch.
        diff = subprocess.run(
            ["git", "diff", "--no-index", "--binary", "--", "/dev/null", str(relative)],
            cwd=repo,
            capture_output=True,
            check=False,
        )
        if diff.returncode != 1:
            raise RelayError("Could not capture untracked file")
        patch += diff.stdout
    (out.parent / "source-commit.txt").write_text(head + "\n")
    (out.parent / "source.patch").write_bytes(patch)
    if patch:
        subprocess.run(
            ["git", "apply", "--binary", "--unsafe-paths", f"--directory={out}", "-"],
            cwd=repo,
            input=patch,
            check=True,
        )
    (out.parent / "validation").mkdir(exist_ok=True)
    write_json(
        out.parent / "validation/source.json",
        {
            "commit": head,
            "dirty": bool(status),
            "patch_applied": bool(patch),
            "included_untracked": [str(p) for p in untracked],
            "untracked_policy": "Only explicitly named untracked files are included",
        },
    )
    return head


def copy_tree(source: Path, target: Path, *, scorer: bool = False) -> None:
    if target.is_relative_to(source):
        raise RelayError(f"Cannot copy a tree into itself: {source}")
    links: dict[Path, Path] = {}
    if scorer:
        for path in source.rglob("*"):
            if path.is_symlink():
                resolved = path.resolve()
                if not resolved.is_relative_to(source):
                    raise RelayError(f"Evaluator symlink points outside its directory: {path}")
                links[path.relative_to(source)] = resolved.relative_to(source)
    shutil.copytree(source, target, symlinks=scorer)
    for path in [target, *target.rglob("*")]:
        if not path.is_symlink():
            executable = path.is_dir() or (scorer and path.stat().st_mode & 0o111)
            path.chmod(0o700 if executable else 0o600)
    for path, destination in links.items():
        link = target / path
        link.unlink()
        link.symlink_to(os.path.relpath(target / destination, link.parent))


def _linked_path(path: Path) -> bool:
    return any(part.is_symlink() for part in (path, *path.parents))


def absolute_task(path: Path) -> dict:
    task = read_json(path)
    for mapping in (
        task.get("inputs", {}),
        task["evaluator"].get("private_inputs", {}),
        task["evaluator"].get("delivery_inputs", {}),
    ):
        for key, value in mapping.items():
            mapping[key] = str((path.parent / Path(value).expanduser()).resolve())
    for obj, key in ((task, "baseline"), (task["evaluator"], "directory")):
        if obj.get(key):
            obj[key] = str((path.parent / Path(obj[key]).expanduser()).resolve())
    return task


def snapshots(config: dict, base: Path, out: Path) -> None:
    """Copy explicit descriptors, not profiles/auth; per-role windows live in descriptors."""
    for role in (None, *config.get("roles", {})):
        override = config if role is None else config["roles"][role]
        effective = role_config(config, role)
        raw = effective.get("snapshot", effective.get("models"))
        if isinstance(raw, dict):
            descriptor = copy.deepcopy(raw)
            name = "pi-models.json" if role is None else f"{role}-models.json"
        elif isinstance(raw, str):
            source = (base / Path(raw).expanduser()).resolve()
            name = source.name
            if name in {"auth.json", "models-store.json"}:
                raise RelayError("Supply a model descriptor, never an auth/profile file")
            descriptor = read_json(source)
        else:
            raise RelayError("Every model requires an explicit snapshot/models descriptor")
        for provider in descriptor.get("providers", {}).values():
            key = provider.get("apiKey")
            if key is not None and (
                not isinstance(key, str) or not re.fullmatch(r"\$[A-Z_][A-Z0-9_]*", key)
            ):
                raise RelayError(
                    "Model descriptor credentials must be environment-variable references"
                )
        try:
            descriptor_model(descriptor, effective)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            raise RelayError(
                f"Invalid model descriptor for {effective['provider']}/{effective['model']}"
            ) from None
        if "contextWindow" in override:
            provider = descriptor["providers"][effective["provider"]]
            model_id = effective["model"]
            entry = next((m for m in provider.get("models", []) if m["id"] == model_id), None)
            model_override = provider.get("modelOverrides", {}).get(model_id, {})
            if entry is None or "contextWindow" in model_override:
                entry = provider.setdefault("modelOverrides", {}).setdefault(model_id, {})
            entry["contextWindow"] = override.pop("contextWindow")
            if role is not None:
                name = f"{role}-models.json"
        target = out / name
        if target.exists() and read_json(target) != descriptor:
            name = f"{role or 'default'}-{name}"
            target = out / name
        if not target.exists():
            write_json(target, descriptor)
        override["snapshot"] = str(target)
        override.pop("models", None)
        if role is not None and raw == config.get("snapshot") and "contextWindow" not in override:
            # Keep inherited fields inherited when no separate descriptor is required.
            if override["snapshot"] == config["snapshot"]:
                override.pop("snapshot")


def model_windows(config: dict) -> dict:
    result = {}
    for role in ("planner", "worker", "experiment_reviewer", "finish_reviewer"):
        model = role_config(config, role)
        raw = model.get("snapshot", model.get("models"))
        if not isinstance(raw, (str, dict)):
            raise RelayError("Every model requires an explicit snapshot/models descriptor")
        descriptor = raw if isinstance(raw, dict) else read_json(Path(raw))
        try:
            result[role] = descriptor_model(descriptor, model).get("contextWindow")
        except (KeyError, FileNotFoundError):
            # The inherited runtime being compared may not have this model.
            result[role] = None
    return result


TEXT_SUFFIXES = {".md", ".json"}
TEXT_LIMIT = 1 << 20


def snapshot_input_texts(task: dict, target: Path) -> None:
    """Record the small public texts roles can read at freeze time; runs keep original paths."""
    roots = {}
    for name, value in sorted(task.get("inputs", {}).items()):
        if not INPUT_NAME.fullmatch(name):
            raise RelayError("Input names must use letters, numbers, '_' or '-'")
        root = Path(value)
        if not _linked_path(root) and root.is_dir():
            roots[name] = root

    for name, root in roots.items():
        # Nested public inputs (e.g. external inside task materials) are recorded once.
        if any(root != other and root.is_relative_to(other) for other in roots.values()):
            continue
        for path in sorted(root.rglob("*")):
            if (
                path.suffix in TEXT_SUFFIXES
                and not path.is_symlink()
                and path.is_file()
                and path.stat().st_size < TEXT_LIMIT
            ):
                destination = target / name / path.relative_to(root)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)


def slurm_settings(reuse: Path | None) -> dict:
    settings: dict = {}
    if reuse is not None:
        if (reuse / "deployment.json").exists():
            return read_json(reuse / "deployment.json")
        files = list(reuse.glob("*.sbatch"))
        if len(files) != 1:
            raise RelayError("Expected exactly one inherited Slurm script")
        for key, value in re.findall(r"^#SBATCH --([\w-]+)=(.*)$", files[0].read_text(), re.M):
            if key in {"job-name", "account", "partition", "time", "mem", "cpus-per-task"}:
                settings[key.replace("-", "_")] = value
        if "cpus_per_task" in settings:
            settings["cpus"] = int(settings.pop("cpus_per_task"))
        launcher = reuse / "launch.py"
        if launcher.exists():
            text = launcher.read_text()
            root_match = re.search(r'ROOT = Path\("([^"]+)"\)', text)
            output_match = re.search(r'output = ROOT / "([^"]+)" / f"([^"{]+)-\{job_id\}"', text)
            if root_match and output_match:
                root = Path(root_match[1])
                settings.update(output_root=str(root / output_match[1]), run_prefix=output_match[2])
                settings["python"] = str(root / ".venv/bin/python")
                settings["log_dir"] = str(root / "logs")
    return settings


def fill(text: str, replacements: dict) -> str:
    """Replace @FIELD@ and @FIELD_Q@ (shell-quoted) placeholders with single-line values."""
    for key, value in replacements.items():
        raw = str(value)
        if "\n" in raw or "\r" in raw:
            raise RelayError("Deployment values must be single-line")
        text = text.replace(f"@{key.upper()}@", raw)
        text = text.replace(f"@{key.upper()}_Q@", shlex.quote(raw))
    return text


def template_checks(template: dict, replacements: dict) -> list[tuple[str, list[str]]]:
    return [
        (name, [fill(part, replacements) for part in command])
        for name, command in template.get("checks", [])
    ]


def validate(package: Path, checks: list[tuple[str, list[str]]]) -> None:
    results = []
    for name, command in checks:
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=120)
            code, output = result.returncode, result.stdout + result.stderr
        except (OSError, subprocess.TimeoutExpired) as error:
            code, output = -1, str(error)
        (package / f"validation/{name}.log").write_text(output)
        results.append({"check": name, "command": command, "returncode": code})
    write_json(package / "validation/checks.json", {"checks": results})
    (package / "validation/README.md").write_text(
        "# Offline validation\n\n| Check | Exit |\n|---|---|\n"
        + "\n".join(f"| {item['check']} | {item['returncode']} |" for item in results)
        + "\n\nNo model/scorer calls, credential reads or job submission.\n"
    )
    if any(item["returncode"] for item in results):
        raise RelayError(f"Package validation failed; see {package}/validation (not sealed)")


def freeze(args: argparse.Namespace) -> dict:
    from .cli import run_plan, runtime_config

    repo = args.repo.resolve(strict=True)
    out = args.out.resolve()
    if out.exists():
        raise RelayError("Choose a new package directory")
    reuse = args.reuse.resolve(strict=True) if args.reuse else None
    task_path = (args.task or (reuse / "task/task.json" if reuse else Path(""))).resolve()
    runtime_path = (
        args.runtime or (reuse / "runtime.template.json" if reuse else Path(""))
    ).resolve()
    if not task_path.is_file() or not runtime_path.is_file():
        raise RelayError("Supply --task and --runtime, or --reuse")
    # Refuse dirty state before creating a partial package.
    if not args.allow_dirty and subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain"]
    ):
        raise RelayError("Worktree has uncommitted/untracked changes; use --allow-dirty explicitly")
    task = absolute_task(task_path)
    original_evaluator = Path(task["evaluator"]["directory"])
    baseline = args.baseline or (Path(task["baseline"]) if task.get("baseline") else None)
    original = baseline.resolve(strict=True) if baseline is not None else None
    private = tuple(Path(path) for path in task["evaluator"].get("private_inputs", {}).values())
    for key, path in task.get("inputs", {}).items():
        check_evaluator_inputs(Path(path), private, original_evaluator, f"Public inputs.{key}")
    for key, path in task["evaluator"].get("delivery_inputs", {}).items():
        check_evaluator_inputs(Path(path), (), original_evaluator, f"Delivery inputs.{key}")
    if out.is_relative_to(original_evaluator) and not original_evaluator.is_relative_to(repo):
        raise RelayError("Package directory cannot be inside the external evaluator directory")
    if original is not None:
        check_evaluator_inputs(original, private, original_evaluator, "Baseline")
        if out.is_relative_to(original):
            raise RelayError("Package directory cannot be inside the baseline directory")
        if any(path.is_symlink() for path in original.rglob("*")):
            raise RelayError("Cannot archive a baseline containing symlinks")
    export_source(repo, args.commit, out / "source", args.allow_dirty, args.include_untracked)
    templates = args.template_dir or resource_path("examples/slurm")
    template = read_json(templates / "template.json")
    if reuse:
        task = relocate(task, reuse, out)
    assert isinstance(task, dict)
    # Rebind repository-owned public code/materials to the archive, regardless of layout.
    for mapping, keys in (
        (task.get("inputs", {}), list(task.get("inputs", {}))),
        (task["evaluator"], ["directory"]),
    ):
        for key in keys:
            path = Path(mapping[key])
            if path.is_relative_to(repo):
                archived = out / "source" / path.relative_to(repo)
                if archived.exists():
                    mapping[key] = str(archived)
    (out / "task").mkdir()
    evaluator = Path(task["evaluator"]["directory"])
    if not (evaluator.is_relative_to(out / "source") and evaluator.is_dir()):
        frozen = out / "task/evaluator"
        copy_tree(original_evaluator, frozen, scorer=True)
        task["evaluator"]["directory"] = str(frozen)
        # Private truth is a separate mount. If stored below the scorer directory,
        # point the frozen task at the copied file as well.
        for key, value in task["evaluator"].get("private_inputs", {}).items():
            path = Path(value)
            if path.is_relative_to(evaluator):
                task["evaluator"]["private_inputs"][key] = str(frozen / path.relative_to(evaluator))
    if original is not None:
        copy_tree(original, out / "task/baseline")
        task["baseline"] = str(out / "task/baseline")
        # Inputs naming the same baseline directory must not keep a temporary prepare path.
        for name, value in task.get("inputs", {}).items():
            path = Path(value) if isinstance(value, str) else None
            if path is not None and path.exists() and path.resolve() == original:
                task["inputs"][name] = str(out / "task/baseline")
    # A caller that prepared the task in a temporary directory names it (the directory is
    # removed after freezing), so the sealed task must not point there. The package's own
    # paths are inside the output directory and stay valid.
    temporary = getattr(args, "temporary_prepare_dir", None)
    if temporary is not None:
        prepared = Path(temporary).resolve()
        leftover = sorted(
            {
                value
                for value in _strings(task)
                if Path(value).is_absolute()
                and Path(value).is_relative_to(prepared)
                and not Path(value).is_relative_to(out)
            }
        )
        if leftover:
            raise RelayError(f"Frozen task still points into its temporary prepare dir: {leftover}")
    write_json(out / "task/task.json", task)
    snapshot_input_texts(task, out / "input-texts")
    config = read_json(runtime_path)
    previous = copy.deepcopy(config)
    # Resolve runtime file paths before relocating inherited package paths.
    for obj in (config, *config.get("roles", {}).values()):
        for field in (
            "snapshot", "models", "auth_file", "runtime_env", "node_modules", "web_search_config"
        ):
            if isinstance(obj.get(field), str):
                obj[field] = str((runtime_path.parent / Path(obj[field]).expanduser()).resolve())
        if isinstance(obj.get("skills"), list):
            obj["skills"] = [
                str((runtime_path.parent / Path(p).expanduser()).resolve())
                for p in obj["skills"]
            ]
        if isinstance(obj.get("auth_fallbacks"), list):
            obj["auth_fallbacks"] = [
                str((runtime_path.parent / Path(p).expanduser()).resolve())
                for p in obj["auth_fallbacks"]
            ]
    inherited = copy.deepcopy(config)
    config.setdefault("memory_guard", True)
    overrides(config, args.set)
    provider_defaults = (
        read_json(templates / "providers.json") if (templates / "providers.json").exists() else {}
    )
    for name, obj in [(None, config), *config.get("roles", {}).items()]:
        provider = obj.get("provider", config["provider"])
        prefix = "" if name is None else f"roles.{name}."
        explicit = any(
            value.split("=", 1)[0] in {prefix + "snapshot", prefix + "models"} for value in args.set
        )
        # Registered providers maintain their current model descriptors. Reuse
        # deployment/runtime settings, not stale copies of those descriptors.
        role_models = (
            name is not None and "models" in obj and "snapshot" not in role_config(config, name)
        )
        if provider in provider_defaults and not explicit and not role_models:
            obj["snapshot"] = str(templates / provider_defaults[provider]["snapshot"])
    if args.cpus is not None:
        config["cpus"] = args.cpus
    config.setdefault("cpus", 1)
    snapshots(config, runtime_path.parent, out)
    write_json(out / "runtime.template.json", config)
    write_json(
        out / "runtime-comparison.json",
        {
            "reference": str(runtime_path),
            "differences": differences(previous, config),
            "model_differences": differences(model_windows(inherited), model_windows(config)),
        },
    )
    settings = {
        "job_name": "harness-run",
        "cpus": config["cpus"],
        "log_dir": str(repo / "logs"),
        "output_root": str(repo / "outputs/harness-runs"),
        "run_prefix": "harness",
        "python": str(repo / ".venv/bin/python"),
        **template.get("settings", {}),
    }
    settings.update(slurm_settings(reuse))
    if args.deployment:
        settings.update(read_json(args.deployment))
    for field in (
        "account",
        "partition",
        "mem",
        "time",
        "job_name",
        "log_dir",
        "output_root",
        "run_prefix",
        "cpus",
        "python",
    ):
        value = getattr(args, field, None)
        if value is not None:
            settings[field] = str(value) if isinstance(value, Path) else value
    for field in template.get("required", []):
        if not settings.get(field):
            raise RelayError(
                f"The deployment template requires an explicit --{field.replace('_', '-')}"
            )
    if settings["cpus"] != config["cpus"]:
        raise RelayError("Deployment and runtime CPU budgets differ; set --cpus explicitly")
    for field in ("log_dir", "output_root"):
        settings[field] = str((repo / Path(settings[field]).expanduser()).resolve())
    # Preserve the venv executable path: resolving its symlink selects system Python.
    settings["python"] = str((repo / Path(settings["python"]).expanduser()).absolute())
    preflights = []
    for obj in ({}, *config.get("roles", {}).values()):
        provider = (config | obj)["provider"]
        command = provider_defaults.get(provider, {}).get("preflight")
        if command and command not in preflights:
            preflights.append(command)
    settings["preflights"] = [
        [str(Path(part).expanduser()) if part.startswith("~/") else part for part in command]
        for command in preflights
    ]
    write_json(out / "deployment.json", settings)
    shutil.copyfile(templates / template.get("launcher", "launch.py"), out / "launch.py")
    replacements = settings | {"repo": str(repo), "package": str(out)}
    script_text = fill((templates / template["script"]).read_text(), replacements)
    if re.search(r"@[A-Z_]+@", script_text):
        raise RelayError("Unresolved deployment template fields")
    script = out / fill(template["output"], replacements)
    if script.parent != out:
        raise RelayError("Deployment script name must be a single file name")
    script.write_text(script_text)
    replacements["script"] = str(script)
    Path(settings["log_dir"]).mkdir(parents=True, exist_ok=True)
    checked, limits = runtime_config(out / "runtime.template.json", check_allocation=False)
    plan = run_plan(Task.load(out / "task/task.json"), checked, limits)
    submit = fill(template["submit"], replacements)
    plan += "\n| Role | contextWindow | compaction |\n|---|---|---|\n"
    for role, window in model_windows(config).items():
        model = role_config(config, role)
        plan += f"| {role} | {window} | {model.get('compaction', {})} |\n"
    plan += "\n| Deployment | Configuration |\n|---|---|\n"
    plan += "\n".join(f"| {key} | {value} |" for key, value in settings.items())
    plan += f"\n\nSource: `{(out / 'source-commit.txt').read_text().strip()}` + `source.patch`.\n"
    plan += (
        "\nPrepared only, NOT started. Launch command (requires approval):\n"
        f"```bash\n{submit}\n```\n"
    )
    (out / "README.md").write_text(plan)
    validate(out, template_checks(template, replacements))
    for path in [*out.rglob("*"), out]:
        if not path.is_symlink():
            path.chmod(0o500 if path.is_dir() or path.stat().st_mode & 0o111 else 0o400)
    return {"package": str(out), "sealed": True, "submitted": False, "submit_command": submit}


def _strings(value: object) -> Iterator[str]:
    """Yield every string nested in a JSON-like value."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
