"""VEC challenge evidence rules and the single-run evidence package.

``package`` reads the old single-run layout (config.json, pi-home/sessions, logs, work);
harness runs are packaged by examples/vec/evidence.py. Secret scanning and redaction come
from the core ``researchrelay.evidence``.
"""

from __future__ import annotations

import getpass
import json
import os
import zipfile
from pathlib import Path

from researchrelay.common import RelayError, load_json, require_new, sha256, utc_now, write_json
from researchrelay.evidence import Redactor, check_secrets, filter_trajectory, named_secrets

LIMIT = 200_000_000  # Conservative MB interpretation for evidence files.
TEAM_LIMIT = 600_000_000
# The challenge key file, scanned in VEC evidence besides the providers' own key files and the
# environment: $VEC_CHALLENGE_KEY_FILE, else $VEC_ROOT/api-key. A missing file is skipped.
_CHALLENGE_KEY_FILE = os.environ.get("VEC_CHALLENGE_KEY_FILE") or (
    f"{os.environ['VEC_ROOT']}/api-key" if os.environ.get("VEC_ROOT") else ""
)
SECRET_FILES = {_CHALLENGE_KEY_FILE: "CHALLENGE_API_KEY"} if _CHALLENGE_KEY_FILE else {}
RESEARCH_SUFFIXES = {".py", ".js", ".ts", ".json", ".jsonl", ".md", ".log", ".txt", ".toml", ".sh"}
RESEARCH_MAX_BYTES = 5_000_000


def _session_prompts(sessions: Path) -> tuple[list[dict], set[tuple[str, str]]]:
    prompts, models = [], set()
    for path in sorted(sessions.rglob("*.jsonl")):
        for line in path.read_text().splitlines():
            entry = json.loads(line)
            message = entry.get("message", {})
            if message.get("role") in {"system", "user"} or entry.get("type") in {
                "compaction",
                "custom_message",
                "context_edit",
            }:
                prompts.append({"session": path.name, "entry": entry})
            if message.get("role") == "assistant":
                models.add((message.get("provider"), message.get("model")))
    return prompts, models


def _strings(value) -> list[str]:
    """Every string inside a JSON value (the system message keeps its text in sections)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    return [text for item in value for text in _strings(item)] if isinstance(value, list) else []


def package(run: Path, *, redact: bool = False) -> dict:
    """Build run/evidence/{trajectory.jsonl.gz, prompts.json, harness.zip, manifest.json}.

    With redact, known secret values are replaced in these copies; the run's own logs are not
    touched and the manifest lists every replacement.
    """
    run = run.resolve()
    # A run stopped outside the harness (e.g. scancel) has no result.json; record that instead.
    result = load_json(run / "result.json") if (run / "result.json").is_file() else None
    config = load_json(run / "config.json")
    evidence = run / "evidence"
    require_new(evidence)
    prompts, models = _session_prompts(run / "pi-home/sessions")
    if not any(p["entry"].get("message", {}).get("role") == "system" for p in prompts):
        raise RelayError("No system prompt in the Pi session files")
    if models and models != {(config["provider"], config["model"])}:
        raise RelayError(f"Session used models other than the configured one: {sorted(models)}")
    task = (run / "task.md").read_text()
    execution = run / "logs/execution.json"
    # Runs since the task moved into Pi's system prompt record how it was delivered; older runs
    # sent task.md as the first user message.
    delivery = (load_json(execution) if execution.is_file() else {}).get("task_delivery")
    if delivery is not None and not any(
        p["entry"].get("message", {}).get("role") == "system"
        and any(task.strip() in text for text in _strings(p["entry"]["message"]))
        for p in prompts
    ):
        raise RelayError("task.md is not in the system prompt recorded in the Pi session files")
    work = run / "work"
    research = sorted(
        p
        for p in work.rglob("*")
        if p.is_file()
        and not p.is_symlink()
        and p.suffix in RESEARCH_SUFFIXES
        and p.stat().st_size <= RESEARCH_MAX_BYTES
        and not {".cache", "home", "pylib"} & set(p.relative_to(work).parts)
    )
    harness = [
        *sorted((run / "harness").iterdir()),
        run / "config.json",
        run / "task.md",
        run / "result.json",
        run / "pi-home/models.json",
        run / "pi-home/settings.json",
        *(run / "logs" / name for name in ("execution.json", "network.jsonl", "operator.jsonl")),
    ]
    harness = [p for p in harness if p.is_file()]
    evidence.mkdir(mode=0o700)
    # The login name appears in host paths (e.g. a sandbox command line seen through ps).
    redactor = (
        Redactor([*named_secrets(SECRET_FILES), ("LOGIN_NAME", getpass.getuser().encode())])
        if redact
        else None
    )
    trajectory = filter_trajectory(
        run / "logs/trajectory.jsonl", evidence / "trajectory.jsonl.gz", redactor
    )
    operator = run / "logs/operator.jsonl"
    write_json(
        evidence / "prompts.json",
        {
            "initial_task": task,
            # null: task.md was the first user message (runs before this field existed).
            "task_delivery": delivery,
            "session_prompts": prompts,
            "operator_messages": [json.loads(line) for line in operator.read_text().splitlines()]
            if operator.exists()
            else [],
        },
    )
    if redactor:
        prompts = evidence / "prompts.json"
        prompts.write_bytes(redactor.apply(prompts.read_bytes(), prompts.name))
    with zipfile.ZipFile(evidence / "harness.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for path in [*harness, *research]:
            name = str(path.relative_to(run))
            if redactor:
                archive.writestr(name, redactor.apply(path.read_bytes(), f"harness.zip:{name}"))
            else:
                archive.write(path, name)
    files = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in evidence.iterdir()}
    for path in evidence.iterdir():
        check_secrets(path, SECRET_FILES)
    if any(item["bytes"] > LIMIT for item in files.values()):
        raise RelayError("Evidence file exceeds 200 MB; files kept for explicit splitting")
    total = sum(item["bytes"] for item in files.values())
    if total > TEAM_LIMIT:
        raise RelayError("This run alone exceeds the team evidence limit")
    manifest = {
        "created_utc": utc_now(),
        "run_id": run.name,
        "mode": config["mode"],
        "eligible_for_submission": bool(result and result.get("candidate")),
        "result_json": "present" if result else "absent: run did not finish through the harness",
        "prediction_sha256": {
            str(p.relative_to(work)): sha256(p)
            for p in sorted((work / "predictions").glob("*.h5ad"))
            if p.is_file() and not p.is_symlink()
        },
        "trajectory": trajectory,
        "evidence_files": files,
        "bytes": total,
        "kinds": {
            "trajectory": "trajectory.jsonl.gz",
            "prompts": "prompts.json",
            "harness": "harness.zip",
        },
        "research_files": [str(p.relative_to(run)) for p in research],
        "redactions": {
            "enabled": redact,
            "note": "Known secret values replaced by <REDACTED:label> in these evidence copies; "
            "the run's raw logs are unchanged."
            if redact
            else None,
            "counts": redactor.counts if redactor else {},
        },
    }
    write_json(evidence / "manifest.json", manifest)
    return manifest
