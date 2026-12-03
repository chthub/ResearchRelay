"""Read mount snapshots; reconstruct old roles without changing their artifacts."""

from __future__ import annotations

import shutil
from pathlib import Path

from ...harness.runfiles import read_json


def role_paths(run, row: dict, config: dict) -> dict:
    base = (run.role_root / row["id"]).absolute()
    root = run.path.absolute()
    recorded = read_json(base / "host/paths.json")
    if isinstance(recorded.get("paths"), list):
        return {"paths": recorded["paths"], "path_source": "recorded"}
    paths = []

    def add(target, source=None, mode="ro", kind="bind"):
        paths.append(
            {
                "target": target,
                "source": str(source) if source else None,
                "mode": mode,
                "kind": kind,
            }
        )

    role, request = row["role"], row["request"]
    effective = config.get("roles", {}).get(role, {})
    inputs = config.get("input_mounts", [])
    source_root = None
    for item in inputs:
        host = item["source"]
        if "/harness-launches/" in host and "/source/" in host:
            source_root = host.split("/source/", 1)[0] + "/source"
            break
    baseline = config.get("baseline")
    if baseline in {None, "none"}:
        baseline = None
    if source_root is None and baseline and "/harness-launches/" in baseline:
        source_root = baseline.split("/task/", 1)[0] + "/source"

    add("/", kind="sandbox")
    for target in ("/usr", "/lib", "/lib64"):
        add(target, target)
    add("/bin", "usr/bin", kind="link")
    add("/sbin", "usr/sbin", kind="link")
    for target, kind in (
        ("/proc", "proc"),
        ("/dev", "dev"),
        ("/tmp", "tmpfs"),
        ("/dev/shm", "tmpfs"),
    ):
        add(target, mode="rw", kind=kind)
    add("/home/agent", kind="dir")
    runtime = effective.get("runtime_env")
    add("/opt/venv", runtime)
    if runtime:
        python = Path(runtime).expanduser() / "bin/python"
        if python.exists():
            prefix = python.resolve().parent.parent
            add(str(prefix), prefix)
    add("/opt/node")  # Old runs did not persist the selected Node executable.
    add("/opt/pi/node_modules", effective.get("node_modules"))
    for item in inputs:
        add(item["target"], item["source"])
    if (base / "host/request.jsonl").is_file():
        add("/materials/host/request.jsonl", base / "host/request.jsonl")
    elif (base / "host/request.json").is_file():
        for name in ("request.json", "budget.json"):
            add("/materials/host/" + name, base / "host" / name)
    else:
        add("/evidence", base / "evidence")
    bridge = (
        "harness-bridge" if "tools" in read_json(base / "host/role.json") else "harness-accounting"
    )
    fixed = {
        "/materials/host/role.json": base / "host/role.json",
        f"/materials/host/{bridge}": f"pi-extensions/{bridge}",
        "/materials/host/netfwd.py": "src/researchrelay/netfwd.py",
        "/materials/host/boot.py": "src/researchrelay/harness/pi_boot.py",
        "/opt/relay/ext/no-detach": "pi-extensions/no-detach",
    }
    if (base / "host/request.jsonl").is_file():
        fixed.pop("/materials/host/role.json")
        fixed = {
            target.replace("/materials/host/", "/opt/harness/"): source
            for target, source in fixed.items()
        }
    else:
        # Older runs lacking a mount snapshot used a separate accounting file.
        legacy = "research-tools/accounting.ts"
        fixed[f"/materials/host/{legacy}"] = f"pi-extensions/{legacy}"
    for target, source in fixed.items():
        host = (
            source
            if isinstance(source, Path)
            else Path(source_root) / source
            if source_root
            else None
        )
        add(target, host)
    rg = shutil.which("rg")
    add("/opt/relay/bin/rg", Path(rg).resolve() if rg else None)
    for index, extension in enumerate(effective.get("extensions", [])):
        source = extension.get("mount") if isinstance(extension, dict) else extension
        add(f"/opt/ext/{index}", Path(source).expanduser() if source else None)
    for skill in effective.get("skills", []):
        source = Path(skill).expanduser()
        add("/opt/skills/" + source.name, source)
    lsp = effective.get("lsp_dir")
    if lsp:
        source = Path(lsp).expanduser()
        add(str(source), source)
    add("/task.md", base / "host/prompt.md")
    add("/work", row.get("workspace"), "rw")
    add("/pi", base / "pi-home", "rw")
    for name in ("models.json", "settings.json", "auth.json"):
        add("/pi/" + name, base / "pi-home" / name)
    add("/run/relay-model.sock", kind="socket")
    if effective.get("network", "logged_proxy") == "logged_proxy":
        add("/run/relay-proxy.sock", kind="socket")
        for target in ("/etc/pki", "/etc/ssl", "/etc/crypto-policies"):
            if Path(target).exists():
                add(target, target)

    def candidate(path):
        if not path:
            return None
        if path == "/materials/baseline":
            return baseline
        prefix = "/materials/candidates/"
        if path.startswith(prefix):
            return root / "candidates" / path[len(prefix) :]
        return None

    add("/materials/evaluations", root / "feedback")
    if baseline:
        add("/materials/baseline", baseline)
    if role in {"planner", "finish_reviewer"}:
        add("/materials/candidates", root / "candidates")
    if role != "planner" and (baseline or request.get("selection")):
        add("/materials/best")
    evaluation = request.get("evaluation_path")
    current = root / "candidates" / Path(evaluation).stem if evaluation else None
    if role == "worker" and request.get("repair"):
        add("/materials/original", current)
        add("/materials/candidate", current)
    if role == "experiment_reviewer" and request.get("scope") == "result":
        add("/materials/candidate", current)
        add("/materials/original", current if not request.get("incremental") else None)
    if role == "finish_reviewer":
        add("/materials/candidate", candidate(request.get("selection", {}).get("candidate")))
        add("/materials/delivery", root / "deliveries" / str(request.get("repair_round", 0)))
        if request.get("delivery_execution", {}).get("kind") == "generated":
            requests = [
                p
                for p in root.glob("evaluations/execution_*/request")
                if p.stat().st_mtime <= row["request_time"]
                and read_json(p / "request.json").get("phase") == "delivery"
            ]
            add(
                "/materials/generation_request",
                max(requests, key=lambda p: p.stat().st_mtime) if requests else None,
            )
    return {"paths": paths, "path_source": "reconstructed"}
