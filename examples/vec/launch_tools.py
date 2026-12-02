"""VEC task defaults and public-training stand-ins; no engine/scheduler changes."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from functools import partial
from pathlib import Path

from vec_tools.paths import add_root

from researchrelay.common import RelayError
from researchrelay.deploy.freeze import (
    add_command,
    export_source,
    freeze,
    overrides,
    snapshots,
)
from researchrelay.harness.runtime import run_plan, runtime_config
from researchrelay.harness.task import Task, read_json, write_json

ROLES = ("planner", "worker", "experiment_reviewer", "finish_reviewer")
REPO = Path(__file__).resolve().parents[2]
SLURM = REPO / "src/researchrelay/deploy/slurm"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="harness_command", required=True)
    add_command(commands)
    freeze_parser = commands.choices["freeze"]
    add_root(freeze_parser)
    freeze_parser.add_argument("--legacy-root", type=Path)
    smoke = commands.add_parser(
        "smoke", help="generate public-only smoke inputs; no run by default"
    )
    smoke.add_argument("--task", choices=["t2-fast"], default="t2-fast")
    smoke.add_argument("--out", type=Path, required=True)
    smoke.add_argument("--repo", type=Path, default=REPO)
    smoke.add_argument("--commit", default="HEAD")
    add_root(smoke)
    smoke.add_argument("--runtime", type=Path)
    smoke.add_argument("--reuse", type=Path)
    smoke.add_argument("--set", action="append", default=[], metavar="FIELD=JSON")
    smoke.add_argument("--cpus", type=int, default=6)
    smoke.add_argument("--python", type=Path, default=REPO / ".venv/bin/python")
    smoke.add_argument(
        "--run", action="store_true", help="requires separately approved model budget"
    )
    return result


def prepare_named_task(args: argparse.Namespace, temporary: Path) -> None:
    name = str(args.task).lower() if args.task else ""
    if name not in {"t1", "t2", "t3"}:
        return
    # A named task is regenerated from current prepare defaults (baseline, role guidance);
    # --reuse then supplies only runtime and deployment. Omit --task to keep a frozen contract.
    args.run_prefix = args.run_prefix or name
    python = args.python or REPO / ".venv/bin/python"
    command = [
        str(python),
        "-B",
        str(REPO / f"examples/vec/prepare_{name}.py"),
        "--out",
        str(temporary / "task"),
    ]
    if name == "t1":
        command += ["--legacy-root", str(args.legacy_root or args.root / "vec-agent")]
        if args.baseline:
            command += ["--baseline-package", str(args.baseline)]
            args.baseline = None  # prepare_t1 resolves the manifest to its source directory.
    else:
        command += ["--root", str(args.root), "--research"]
        if args.baseline:
            command += ["--baseline-dir", str(args.baseline)]
            args.baseline = None
    subprocess.run(
        command,
        check=True,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO / "src")),
    )
    args.task = temporary / "task/task.json"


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


def check_prepared_task(task: dict, out: Path, *, prepared: Path) -> None:
    # The temporary directory disappears after freeze; the package itself stays valid.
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


def default_runtime(root: Path) -> dict:
    return {
        "provider": "glm-local",
        "model": "glm-5.3-flash-local",
        "thinking": "high",
        "snapshot": str(SLURM / "glm-models.json"),
        "runtime_env": str(root / "vec-agent/envs/experiment"),
        "node_modules": str(root / "vec-agent/node_modules"),
        "cpus": 6,
        "max_workers": 1,
        "max_worker_retries": 1,
        "seconds": 1800,
        "candidates": 1,
        "model_calls": 60,
        "default_tools": ["+codemode"],
        "extensions": [
            {"mount": "~/.pi/agent/npm", "load": "node_modules/pi-web-access"},
            {"mount": "~/pi_development/pi-lsp-adapter", "load": "."},
            {"mount": "~/pi_development/pi-async-bash", "load": "."},
        ],
        "skills": [str(root / "vec-agent/agent-skills/paper-lookup")],
        "network": "logged_proxy",
        "web_search_config": "~/.pi/agent/web-search.json",
        "lsp_dir": "~/.pi/agent/lsp",
        "roles": {role: {"thinking": "high"} for role in ROLES},
        "compaction": {"enabled": True, "reserveTokens": 50000, "keepRecentTokens": 20000},
    }


def prepare_smoke(args: argparse.Namespace) -> dict:
    out = args.out.resolve()
    if out.exists():
        raise RelayError("Choose a new smoke directory")
    available = sorted(os.sched_getaffinity(0))
    if not 1 <= args.cpus <= min(8, len(available)):
        raise RelayError("Smoke CPU limit must be 1..8 and fit current CPU affinity")
    out.mkdir(parents=True)
    (out / "validation").mkdir()
    export_source(args.repo.resolve(), args.commit, out / "source", False, [], exact_commit=True)
    task = read_json(out / "source/tests/fixtures/t2-fast-task.json")
    public = args.root.resolve() / "task-inputs/T2-research"
    task["name"] = "vec_t2_fast_glm_public_standin"
    task["instructions"] += (
        "\nThis smoke uses public stand-ins for all truths and delivery references. "
        "Embryo reference is E7.25 and its stand-in truth is E8.0; "
        "heart reference is E8.75 and its stand-in truth is E9.5; "
        "board names denote ABI cases only. Use a simple reference-copy predictor "
        "with correct panel order and cell-count limits. Do not access T2-val or "
        "perform research optimization. Only engineering completion is judged.\n"
    )
    for name, value in task["inputs"].items():
        task["inputs"][name] = value.replace("/VEC_ROOT/task-inputs/T2", str(public)).replace(
            "/VEC_ROOT", str(args.root.resolve())
        )
    for kind, stage in (("embryo", "E7.25"), ("heart", "E8.75")):
        for suffix in ("", "_delivery"):
            task["inputs"][f"{kind}_reference{suffix}"] = str(public / f"data/{stage}.h5ad")
    truth_dir = out / "public-standin-truth"
    truth_dir.mkdir()
    task["evaluator"]["private_inputs"] = {}
    for kind, stage in (("embryo", "E8.0"), ("heart", "E9.5")):
        source = public / f"data/{stage}.h5ad"
        target = truth_dir / f"{kind}_truth.h5ad"
        shutil.copyfile(source, target)
        task["evaluator"]["private_inputs"][f"{kind}_truth"] = str(target)
    task["evaluator"]["directory"] = str(out / "source/examples/vec")
    task["evaluator"]["delivery_inputs"] = {
        f"{kind}_reference_delivery": task["inputs"][f"{kind}_reference_delivery"]
        for kind in ("embryo", "heart")
    }
    write_json(out / "task.json", task)
    Task.load(out / "task.json")
    runtime_path = args.runtime or (args.reuse / "runtime.template.json" if args.reuse else None)
    if runtime_path:
        config = read_json(runtime_path)
        for obj in (config, *config.get("roles", {}).values()):
            for key in ("snapshot", "runtime_env", "node_modules", "auth_file"):
                if isinstance(obj.get(key), str):
                    obj[key] = str(
                        (runtime_path.resolve().parent / Path(obj[key]).expanduser()).resolve()
                    )
    else:
        config = default_runtime(args.root.resolve())
    # Preserve inherited tools/skills/extensions; only the default role/model/budgets change.
    config.update(
        provider="glm-local",
        model="glm-5.3-flash-local",
        thinking="high",
        snapshot=str(SLURM / "glm-models.json"),
        cpus=args.cpus,
        max_workers=1,
        candidates=1,
        model_calls=60,
        seconds=1800,
        compaction={"enabled": True, "reserveTokens": 50000, "keepRecentTokens": 20000},
    )
    config.pop("auth_file", None)
    for role in config.setdefault("roles", {role: {} for role in ROLES}).values():
        for key in (
            "provider",
            "model",
            "snapshot",
            "auth_file",
            "compaction",
            "contextWindow",
        ):
            role.pop(key, None)
        role["thinking"] = "high"
    overrides(config, args.set)
    if config["cpus"] != args.cpus:
        raise RelayError("Use --cpus for both the runtime CPU budget and taskset limit")
    snapshots(config, out, out)
    write_json(out / "runtime.json", config)
    checked, limits = runtime_config(out / "runtime.json", check_allocation=False)
    (out / "README.md").write_text(run_plan(Task.load(out / "task.json"), checked, limits))
    command = [
        str(args.python.absolute()),
        "-B",
        "-m",
        "researchrelay.harness",
        "run",
        "--task",
        str(out / "task.json"),
        "--runtime",
        str(out / "runtime.json"),
        "--out",
        str(out / "run"),
        "--approve",
    ]
    affinity = ",".join(map(str, available[: args.cpus]))
    env_command = [
        "env",
        "PYTHONDONTWRITEBYTECODE=1",
        f"PYTHONPATH={out / 'source/src'}",
        f"OMP_NUM_THREADS={args.cpus}",
        f"MKL_NUM_THREADS={args.cpus}",
        f"OPENBLAS_NUM_THREADS={args.cpus}",
    ]
    run = [*env_command, "taskset", "-c", affinity, *command]
    deployment = read_json(SLURM / "providers.json")
    preflights = []
    for role in ({}, *config.get("roles", {}).values()):
        command = deployment.get((config | role)["provider"], {}).get("preflight")
        if command:
            text = shlex.join(
                [
                    str(Path(part).expanduser()) if part.startswith("~/") else part
                    for part in command
                ]
            )
            if text not in preflights:
                preflights.append(text)
    shell = " && ".join([*preflights, f"exec {shlex.join(run)}"])
    background = (
        f"nohup bash -c {shlex.quote(shell)} > "
        f"{shlex.quote(str(out / 'smoke.log'))} 2>&1 < /dev/null &"
    )
    audit = shlex.join(
        [
            "env",
            "PYTHONDONTWRITEBYTECODE=1",
            f"PYTHONPATH={REPO / 'src'}",
            str(args.python.absolute()),
            "-B",
            "-m",
            "researchrelay.harness",
            "audit",
            "--run",
            str(out / "run"),
        ]
    )
    (out / "commands.sh").write_text(
        "# Run only after approval; bound to this node's CPU affinity.\n"
        f"{background}\n# After completion (offline, no scorer/model):\n{audit}\n"
    )
    result = {
        "directory": str(out),
        "started": False,
        "run_command": background,
        "audit_command": audit,
    }
    if args.run:
        print((out / "README.md").read_text(), flush=True)
        # A detached child belongs to the current allocation; it cannot outlive that allocation.
        log = (out / "smoke.log").open("xb")
        try:
            child = subprocess.Popen(
                ["bash", "-c", shell],
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        finally:
            log.close()
        result.update(started=True, pid=child.pid)
        write_json(
            out / "process.json", {"pid": child.pid, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
        )
    return result


def main() -> int:
    try:
        args = parser().parse_args()
        if args.harness_command == "smoke":
            result = prepare_smoke(args)
        else:
            with tempfile.TemporaryDirectory(prefix="vec-launch-task-") as temporary:
                prepared = Path(temporary).resolve()
                prepare_named_task(args, prepared)
                check = (
                    partial(check_prepared_task, prepared=prepared)
                    if args.task == prepared / "task/task.json"
                    else None
                )
                result = freeze(args, check_task=check)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (RelayError, OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
