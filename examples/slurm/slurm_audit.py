"""Optional Slurm accounting for stored runs; missing sacct is nonfatal."""

from __future__ import annotations

import csv
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from researchrelay.harness.runfiles import lineage_runs

FIELDS = (
    "JobID,JobName,State,ExitCode,Start,End,Elapsed,ElapsedRaw,AllocCPUS,CPUTimeRAW,TotalCPU,MaxRSS"
)


def duration(value: str) -> float | None:
    if not value:
        return None
    days, clock = value.split("-", 1) if "-" in value else ("0", value)
    parts = [float(v) for v in clock.split(":")]
    return int(days) * 86400 + sum(v * 60**i for i, v in enumerate(reversed(parts)))


def audit(run_dir: Path, out_dir: Path, options: dict | None = None) -> dict:
    options = options or {}
    jobs = options.get("job_ids", [])
    if isinstance(jobs, (str, int)):
        jobs = str(jobs).split(",")
    jobs = [str(j) for j in jobs]
    if not jobs:
        for run in [*reversed(lineage_runs(run_dir)), run_dir]:
            match = re.search(r"(?:^|[-_])(\d{5,10})$", run.parent.name)
            if match:
                jobs.append(match[1])
    jobs = list(dict.fromkeys(jobs))
    report: dict = {
        "status": "unavailable",
        "job_ids": jobs,
        "job_id_source": "explicit" if options.get("job_ids") else "run_directory_suffix",
        "rows": [],
        "jobs": [],
        "interruption_gaps": [],
    }
    executable = shutil.which("sacct")
    if not executable or not jobs:
        report["reason"] = (
            "sacct not installed" if not executable else "No job IDs found; supply job_ids"
        )
    elif not all(re.fullmatch(r"\d+(?:_\d+)?", j) for j in jobs):
        report["reason"] = "Invalid job ID"
    else:
        command = [
            executable,
            "-j",
            ",".join(jobs),
            "--units=K",
            "--parsable2",
            "--format=" + FIELDS,
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=30, check=False
            )
            (out_dir / "slurm.txt").write_text(result.stdout)
            if result.returncode:
                report["reason"] = result.stderr.strip() or f"sacct exit {result.returncode}"
            else:
                report["rows"] = list(csv.DictReader(result.stdout.splitlines(), delimiter="|"))
                for job in jobs:
                    related = [r for r in report["rows"] if r.get("JobID", "").split(".")[0] == job]
                    main = next((r for r in related if r["JobID"] == job), None)
                    if not main:
                        continue
                    rss = [
                        float(r["MaxRSS"].removesuffix("K"))
                        for r in related
                        if r.get("MaxRSS", "").endswith("K")
                    ]
                    cpu = next((r["TotalCPU"] for r in [main, *related] if r.get("TotalCPU")), "")
                    report["jobs"].append(
                        {
                            "job_id": job,
                            "state": main.get("State"),
                            "start": main.get("Start"),
                            "end": main.get("End"),
                            "elapsed_seconds": int(main["ElapsedRaw"])
                            if main.get("ElapsedRaw")
                            else None,
                            "allocated_cpus": int(main["AllocCPUS"])
                            if main.get("AllocCPUS")
                            else None,
                            "total_cpu_seconds": duration(cpu),
                            "max_rss_kib": max(rss) if rss else None,
                        }
                    )
                timed = sorted(
                    [
                        r
                        for r in report["jobs"]
                        if re.match(r"\d{4}-", r["start"] or "")
                        and re.match(r"\d{4}-", r["end"] or "")
                    ],
                    key=lambda r: r["start"],
                )
                for previous, current in zip(timed, timed[1:]):
                    gap = (
                        datetime.fromisoformat(current["start"])
                        - datetime.fromisoformat(previous["end"])
                    ).total_seconds()
                    report["interruption_gaps"].append(
                        {
                            "previous_job": previous["job_id"],
                            "next_job": current["job_id"],
                            "seconds": max(0, gap),
                            "source": "sacct_start_end",
                        }
                    )
                report["status"] = "available" if report["jobs"] else "unavailable"
                if not report["jobs"]:
                    report["reason"] = "No accounting rows for requested jobs"
        except (OSError, subprocess.TimeoutExpired, ValueError) as error:
            report["reason"] = str(error)
    lines = [
        "# Optional Slurm audit",
        "",
        f"Status: {report['status']}",
        "Times use sacct's timezone; MaxRSS is maximum reported step RSS, not a sum.",
        "",
    ]
    lines += [str(job) for job in report["jobs"]] or [report.get("reason", "unavailable")]
    lines += ["", str(report["interruption_gaps"])]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    return report
