"""Standalone deployment launcher copied into each frozen package (no model in preflight).

Under Slurm the run is named after SLURM_JOB_ID and uses SLURM_CPUS_PER_TASK. Elsewhere it is
named after RELAY_RUN_ID, or local-<UTC time> when unset, and uses the runtime's CPU budget.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def stamp(message: str) -> None:
    print(f"[{datetime.now(timezone.utc).isoformat()}] {message}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--startup-check", action="store_true")
    parser.add_argument(
        "--package", type=Path, help="frozen package to run; default: this launcher's directory"
    )
    parser.add_argument(
        "--resume-from", type=Path, help="interrupted run/ directory continued with this package"
    )
    parser.add_argument("--extra-seconds", type=int)
    args = parser.parse_args()
    if args.extra_seconds is not None and (not args.resume_from or args.extra_seconds <= 0):
        parser.error("--extra-seconds requires --resume-from and a positive integer")
    package = (args.package or Path(__file__).resolve().parent).resolve(strict=True)
    resume = (
        ["--resume-from", str(args.resume_from.resolve(strict=True))] if args.resume_from else []
    )
    if args.extra_seconds is not None:
        resume.extend(["--extra-seconds", str(args.extra_seconds)])
    deployment = json.loads((package / "deployment.json").read_text())
    config = json.loads((package / "runtime.template.json").read_text())
    environment = dict(
        os.environ, PYTHONPATH=str(package / "source/src"), PYTHONDONTWRITEBYTECODE="1"
    )
    python = deployment["python"]
    if args.startup_check:
        # Offline means no tunnel, credentials, model or evaluator execution.
        for action in ("check", "prepare"):
            subprocess.run(
                [
                    python,
                    "-B",
                    "-m",
                    "researchrelay.harness",
                    action,
                    "--task",
                    str(package / "task/task.json"),
                    "--runtime",
                    str(package / "runtime.template.json"),
                    *(resume if action == "prepare" else []),
                ],
                env=environment,
                check=True,
            )
        stamp("startup check complete; model_calls=0 scorer_calls=0")
        return 0
    job = (
        os.environ.get("SLURM_JOB_ID")
        or os.environ.get("RELAY_RUN_ID")
        or datetime.now(timezone.utc).strftime("local-%Y%m%dT%H%M%SZ")
    )
    output = Path(deployment["output_root"]) / f"{deployment['run_prefix']}-{job}"
    output.mkdir(parents=True, exist_ok=False)
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        config["cpus"] = int(os.environ["SLURM_CPUS_PER_TASK"])
    for command in deployment.get("preflights", []):
        subprocess.run(command, check=True, timeout=50)
    runtime = output / "runtime.json"
    runtime.write_text(json.dumps(config, indent=2) + "\n")
    command = [
        python,
        "-B",
        "-m",
        "researchrelay.harness",
        "run",
        "--task",
        str(package / "task/task.json"),
        "--runtime",
        str(runtime),
        "--out",
        str(output / "run"),
        "--approve",
        *resume,
    ]
    stamp(f"stage=run output={output} cpus={config['cpus']}")
    seconds = config.get("seconds", 3600)
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Runtime seconds must be finite and positive")
    prior = json.loads((args.resume_from / "result.json").read_text()) if args.resume_from else {}
    remaining = (
        seconds
        + sum(item["seconds"] for item in prior.get("time_extensions", []))
        + (args.extra_seconds or 0)
        - prior.get("elapsed_seconds", 0)
    )
    child = subprocess.Popen(command, env=environment, start_new_session=True)

    def forward(_signum: int, _frame: object) -> None:
        if child.poll() is None:
            child.send_signal(signal.SIGINT)

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    start = time.monotonic()
    while True:
        try:
            code = child.wait(timeout=300)
            break
        except subprocess.TimeoutExpired:
            elapsed = time.monotonic() - start
            stamp(
                f"elapsed_seconds={elapsed:.0f} "
                f"remaining_budget_seconds={max(0, remaining - elapsed):.0f}"
            )
    result_file = output / "run/result.json"
    if not result_file.is_file():
        raise SystemExit(f"Run stopped before writing result.json (exit {code}); output={output}")
    result = json.loads(result_file.read_text())
    task = json.loads((package / "task/task.json").read_text())
    delivered = all(
        (output / "run/delivery" / name).is_file()
        for name in task.get("delivery_outputs", task["outputs"])
    )
    if (
        code
        or result["status"] != "completed"
        or not (result["shutdown_confirmed"] and result["delivered"] and delivered)
    ):
        raise ValueError(f"Run incomplete; preserved output={output}")
    (output / "_SUCCESS").write_text(f"completed; goal_met={result.get('goal_met')}\n")
    stamp(f"{deployment['job_name']} complete; output={output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
