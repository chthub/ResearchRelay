"""Offline competition evidence for generic harness runs; never upload or invoke models."""

from __future__ import annotations

import argparse
import getpass
import gzip
import hashlib
import io
import json
import os
import re
import zipfile
from collections import Counter
from pathlib import Path

from vec_tools.evidence import LIMIT, SECRET_FILES, TEAM_LIMIT

from researchrelay.common import RelayError, sha256, utc_now
from researchrelay.evidence import (
    DROPPED_EVENTS,
    OPAQUE_FIELDS,
    PATTERNS,
    Redactor,
    check_secrets,
    known_secrets,
)
from researchrelay.harness.task import RESPONSE_FIELDS, read_json

TEXT_SUFFIXES = {".py", ".md", ".json", ".txt", ".toml", ".yaml", ".yml", ".sh"}
DATA_SUFFIXES = {".h5ad", ".h5", ".hdf5", ".npz", ".npy", ".parquet", ".csv", ".tsv"}
SKIP_PARTS = {".git", "__pycache__", "node_modules", ".venv"}
# No account credential files are read from run, sessions, or launch trees.
CREDENTIAL_NAMES = {"auth.json", "api-key", ".env", "gateway-token", "depseek-apikey"}
PRIVACY_PATTERNS = [
    ("HOME_PATH", re.compile(rb"/(?:users/[^/\s\"'<>]+/|home/)[^/\s\"'<>]+"), b"<HOME>"),
    ("HOME_PATH", re.compile(rb"~(?=/|\\/)"), b"<HOME>"),
    ("PROJECT_PATH", re.compile(rb"/fs/ess/PAS\d+/[^/\s\"'<>]+"), b"<PROJECT>"),
    (
        "ACCOUNT_DIRECTORY",
        re.compile(rb"(?<=\.pi/)agent(?:-[A-Za-z0-9]+)?(?![\w-])"),
        b"<ACCOUNT>",
    ),
    ("ACCOUNT_DIRECTORY", re.compile(rb"(?<=[\"'])agent(?=[\"'])"), b"<ACCOUNT>"),
    (
        "EMAIL",
        # A boundary and bounded local/domain parts avoid quadratic scans of long
        # provider-encrypted reasoning strings with no @ character. The data are JSON
        # bytes: a match may start right after an escape such as \n but never consume
        # its letter (e.g. code "\nx=a@np.diag" must stay valid JSON).
        re.compile(
            rb"(?:(?<=\\[nrtbf])|(?<![A-Za-z0-9.!#$%&'*+/=?^_`{|}~\\-]))"
            rb"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}@"
            rb"(?:[A-Za-z0-9-]{1,63}\.)+[A-Za-z]{2,63}\b"
        ),
        b"<EMAIL>",
    ),
    (
        "PROJECT_ID",
        re.compile(rb"(?:(?<=\\[nrtbf])|\b)(?:PAS|PCON)\d+\b", re.I),
        b"<PROJECT_ID>",
    ),
    (
        "TEAM_IDENTIFIER",
        re.compile(rb"""(?i)(["'](?:team[_ -]?id|teamId)["']\s*:\s*)\d+"""),
        rb'\g<1>"<TEAM_ID>"',
    ),
    (
        "TEAM_IDENTIFIER",
        re.compile(rb"""(?i)((?:team[_ -]?id|teamId)["']?\s*[:=]\s*["']?)(?!<)[\w-]+"""),
        rb"\g<1><TEAM_ID>",
    ),
    (
        "ACCOUNT_LABEL",
        re.compile(
            rb"""((?<![A-Za-z_])(?:[Aa]ccount|[Uu]sername|[Ll]ogin)["']?\s*[:=]\s*["']?)(?!<)[A-Za-z][\w-]*"""
        ),
        rb"\g<1><ACCOUNT>",
    ),
]
# Infer identities from host home paths only. /home/agent and /home/session are
# generic sandbox directories and must not turn code identifiers into placeholders.
HOME_CAPTURE = re.compile(rb"/users/([A-Za-z0-9._-]+)/([A-Za-z0-9._-]+)")


def encoded(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()


def records(path: Path):
    with path.open("rb") as handle:
        for number, line in enumerate(handle, 1):
            try:
                yield number, json.loads(line)
            except ValueError:
                # Preserve malformed lines as explicitly labelled raw text, never silently drop.
                yield number, {"type": "unparsed_line", "text": line.decode("utf-8", "replace")}


class Sanitizer:
    """Use the shared Redactor; retain categories/counts only, never original values."""

    def __init__(self, corpus: list[bytes], config: dict | None = None):
        self.known = known_secrets(SECRET_FILES, config=config)
        self.redactor = Redactor([("KNOWN_SECRET", value) for value in self.known])
        identities = {getpass.getuser().encode(), Path.home().name.encode()}
        identities.update(
            os.environ[key].encode() for key in ("USER", "LOGNAME") if os.environ.get(key)
        )
        for data in corpus:
            for match in HOME_CAPTURE.finditer(data):
                identities.update(part for part in match.groups() if part)
        # Local Pi account directory names (e.g. ~/.pi/agent-*) are private labels; read them
        # from this host rather than listing them in source.
        pi_home = Path.home() / ".pi"
        identities.update(
            entry.name.encode()
            for entry in (pi_home.iterdir() if pi_home.is_dir() else [])
            if entry.is_dir() and entry.name.startswith("agent-")
        )
        self.identities = [
            re.compile(
                rb"(?:(?<=\\[nrtbf])|(?<![A-Za-z0-9]))" + re.escape(value) + rb"(?![A-Za-z0-9])",
                re.I,
            )
            for value in sorted(identities, key=lambda value: (-len(value), value))
            if len(value) >= 3 and value not in {b"<HOME>", b"<PROJECT>", b"<ACCOUNT>"}
        ]

    def _replace(self, data: bytes, where: str, category: str, pattern, replacement: bytes):
        data, count = pattern.subn(replacement, data)
        if count:
            counts = self.redactor.counts.setdefault(where, {})
            counts[category] = counts.get(category, 0) + count
        return data

    def apply(self, data: bytes, where: str) -> bytes:
        def normalize(value):
            if isinstance(value, dict):
                result = {}
                for key, item in value.items():
                    category, replacement = None, ""
                    if key.lower().replace("_", "").replace(" ", "") == "teamid":
                        category, replacement = "TEAM_IDENTIFIER", "<TEAM_ID>"
                    elif key.lower() in {"account", "username", "login"} and isinstance(item, str):
                        category, replacement = "ACCOUNT_LABEL", "<ACCOUNT>"
                    if category and item is not None and not str(item).startswith("<"):
                        counts = self.redactor.counts.setdefault(where, {})
                        counts[category] = counts.get(category, 0) + 1
                        item = replacement
                    result[key] = normalize(item)
                return result
            if isinstance(value, list):
                return [normalize(item) for item in value]
            if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
                try:
                    nested = json.loads(value)
                except ValueError:
                    return value
                if isinstance(nested, (dict, list)):
                    return json.dumps(normalize(nested), ensure_ascii=False)
            return value

        try:
            parsed = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            parsed = None
        if isinstance(parsed, (dict, list)):
            data = (
                json.dumps(
                    normalize(parsed), ensure_ascii=False, indent=2 if b"\n  " in data else None
                )
                + "\n"
            ).encode()
        data = self.redactor.apply(data, where)
        for category, pattern, replacement in PRIVACY_PATTERNS:
            data = self._replace(data, where, category, pattern, replacement)
        for pattern in self.identities:
            data = self._replace(data, where, "USERNAME", pattern, b"<USER>")
        # Use the same opaque-reasoning exception as researchrelay.evidence; known values
        # above are still removed everywhere, including encrypted signatures.
        for pattern in PATTERNS:
            masked = OPAQUE_FIELDS.sub(rb'"\1":""', data)
            matches = sorted(set(pattern.findall(masked)), key=len, reverse=True)
            if matches:
                data = Redactor.apply(_PatternRedactor(self.redactor.counts, matches), data, where)
        return data

    def scan(self, data: bytes) -> dict[str, int]:
        masked = OPAQUE_FIELDS.sub(rb'"\1":""', data)
        return {
            "known_secrets": sum(data.count(value) for value in self.known),
            "secret_patterns": sum(len(pattern.findall(masked)) for pattern in PATTERNS),
            "privacy": sum(len(pattern.findall(data)) for _, pattern, _ in PRIVACY_PATTERNS)
            + sum(len(pattern.findall(data)) for pattern in self.identities),
        }


class _PatternRedactor(Redactor):
    def __init__(self, counts: dict[str, dict[str, int]], matches: list[bytes]):
        super().__init__([("SECRET_PATTERN", match) for match in matches])
        self.counts = counts


def frozen_files(launch: Path) -> tuple[list[Path], dict[str, int]]:
    required = [
        launch / name
        for name in (
            "launch.py",
            "runtime.template.json",
            "deployment.json",
            "task/task.json",
            "README.md",
        )
    ]
    for path in required:
        if not path.is_file() or path.is_symlink():
            raise RelayError("Missing or symlinked required frozen configuration")
    task_file = launch / "task/task.json"
    evaluator = json.loads(task_file.read_text("utf-8")).get("evaluator", {})
    private = {
        (task_file.parent / name).resolve()
        for name in evaluator.get("private_inputs", {}).values()
    }
    source = launch / "source"
    # Freeze leaves these paths at their original locations, even for tracked files.
    # Without an original checkout root in the manifest, exclude any possible archive copy.
    private_copies = {
        source / origin.relative_to(parent)
        for origin in private
        for parent in origin.parents
    }
    selected, excluded = list(required), Counter()
    for folder in ("source", "input-texts", "task/baseline"):
        root = launch / folder
        if folder == "source" and not root.is_dir():
            raise RelayError("Missing frozen source tree")
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(launch)
            if path.is_symlink():
                excluded["symlink"] += 1
            elif not path.is_file():
                continue
            elif SKIP_PARTS.intersection(relative.parts) or path.name in CREDENTIAL_NAMES:
                excluded["cache_or_credentials"] += 1
            elif (
                any(part.endswith("-val") for part in relative.parts)
                or any(path.is_relative_to(origin) for origin in private | private_copies)
            ):
                excluded["private_directory"] += 1
            elif path.suffix.lower() in DATA_SUFFIXES:
                excluded["data_matrix_or_array"] += 1
            elif folder == "task/baseline" and (
                path.suffix.lower() not in TEXT_SUFFIXES or path.stat().st_size > 5_000_000
            ):
                excluded["baseline_nontext_or_large"] += 1
            else:
                selected.append(path)
    return selected, dict(excluded)


PREAMBLE = re.compile(r'RESEARCH_AGENT_PREAMBLE\s*=\s*("(?:[^"\\]|\\.)*")')
DROP_DOCS = re.compile(r"\{\s*docs\s*,\s*\.\.\.sections\s*\}")
DROP_RULE = re.compile(r"sections\.rules\.replace\(\s*/(.+)/([a-z]*),\s*\"\"\s*,?\s*\)")


def parse_rules(source: str) -> dict:
    if "context_with_system" not in source:
        return {"state": "original"}
    preamble = PREAMBLE.search(source)
    rule = DROP_RULE.search(source)
    if not preamble:
        return {"state": "unknown"}
    flags = re.MULTILINE if rule and "m" in rule[2] else 0
    return {
        "state": "rewritten",
        "preamble": json.loads(preamble[1]),
        "drop_docs": bool(DROP_DOCS.search(source)),
        "drop_rule": re.compile(rule[1], flags) if rule else None,
    }


def project(sections: list[dict], rules: dict) -> tuple[list[dict], list[str]]:
    """Apply the rewrite; returns the sections sent and which changes took effect."""
    if rules["state"] != "rewritten":
        return sections, []
    changes = []
    sent = []
    for section in sections:
        name, text = section["name"], section["text"]
        if name == "docs" and rules["drop_docs"]:
            changes.append("docs")
            continue
        if name == "preamble" and text != rules["preamble"]:
            text = rules["preamble"]
            changes.append("preamble")
        if name == "rules" and rules["drop_rule"]:
            kept = rules["drop_rule"].sub("", text)
            if kept != text:
                text = kept
                changes.append("rules")
        sent.append({"name": name, "text": text})
    return sent, changes


def collect(run: Path, launch: Path) -> tuple[dict, list[tuple[Path, str, str]], dict]:
    task = json.loads((launch / "task/task.json").read_bytes())
    runtime = json.loads((launch / "runtime.template.json").read_bytes())
    roles = {}
    common = (launch / "source/config/harness-roles/common.md").read_text()
    for role in RESPONSE_FIELDS:
        config = {**runtime, **runtime.get("roles", {}).get(role, {})}
        roles[role] = {
            "model_config": {key: config[key] for key in ("provider", "model", "thinking")},
            "frozen_system_prompt": common
            + "\n\n"
            + (launch / f"source/config/harness-roles/{role}.md").read_text(),
            "task_instructions": task["instructions"],
            "role_instruction": task.get("role_instructions", {}).get(role, ""),
        }
    instances, trajectories = {}, []
    for path in sorted((run / "agents").glob("*/logs/trajectory.jsonl")):
        agent = path.parent.parent
        info = json.loads((agent / "host/role.json").read_bytes())
        role = info["role"]
        prompt = (agent / "host/prompt.md").read_text()
        if role not in roles or prompt != roles[role]["frozen_system_prompt"]:
            raise RelayError("Observed system prompt does not match frozen role source")
        instances[agent.name] = {
            "role": role,
            "system_prompt": prompt,
            "request_records": [entry for _, entry in records(agent / "host/request.jsonl")],
        }
        trajectories.append((path, role, agent.name))
    if not trajectories:
        raise RelayError("No authoritative host-side trajectories")
    host_messages, observed = [], set()
    incomplete_model_records = 0
    for line, event in records(run / "events.jsonl"):
        if event.get("type") == "host_message":
            host_messages.append({"source_line": line, **event})
            instance = instances.get(event["instance"])
            if instance is None or event["system_prompt"] != instance["system_prompt"]:
                raise RelayError("Host message system prompt differs from instance prompt")
        if event.get("type") == "model_request":
            model = tuple(event.get(key) for key in ("role", "provider", "model"))
            if all(isinstance(value, str) for value in model):
                observed.add(model)
            else:
                incomplete_model_records += 1
    if not host_messages:
        raise RelayError("No actual host prompt records")
    session_prompts = []
    projection_path = launch / "source/pi-extensions/harness-accounting/index.ts"
    projection_rules = (
        parse_rules(projection_path.read_text())
        if projection_path.is_file()
        else {"state": "unknown"}
    )
    for path in sorted((run / "sessions").rglob("*.jsonl")):
        for line, entry in records(path):
            message = entry.get("message")
            message_role = message.get("role") if isinstance(message, dict) else None
            if message_role in {"system", "user"} or entry.get("type") in {
                "compaction",
                "custom_message",
                "context_edit",
                "model_change",
                "thinking_level_change",
            }:
                item = {"source": str(path.relative_to(run)), "line": line, "entry": entry}
                if message_role == "system" and isinstance(message, dict):
                    sections = [
                        {"name": key, "text": text}
                        for key, text in message.get("sections", {}).items()
                    ]
                    sent, changes = project(sections, projection_rules)
                    item["system_prompt_sent"] = {
                        "state": projection_rules["state"],
                        "sections": sent,
                        "changes": changes,
                        "source": "source/pi-extensions/harness-accounting/index.ts",
                    }
                session_prompts.append(item)
    prompts = {
        "framework": "vec-agent harness-generic (custom orchestration), Pi coding agent runtime",
        "system_prompt_scope": (
            "Host-provided addenda and original native system messages are retained. "
            "system_prompt_sent applies the recorded frozen accounting extension's section "
            "projection and is labelled separately "
            "from the native session record. No provider requests are invented."
        ),
        "roles": roles,
        "instances": instances,
        "host_messages": host_messages,
        "session_prompts": session_prompts,
        "observed_models": [
            dict(zip(("role", "provider", "model"), model)) for model in sorted(observed)
        ],
        "model_records_missing_provider_or_model": incomplete_model_records,
    }
    sources = {
        str(path.relative_to(run)): {"sha256": sha256(path), "bytes": path.stat().st_size}
        for path in [run / "events.jsonl", run / "result.json"]
    }
    return prompts, trajectories, sources


def package(run: Path, launch: Path) -> dict:
    """Create only a new run/evidence directory; scan before publishing any artifact."""
    run, launch = run.resolve(), launch.resolve()
    target = run / "evidence"
    if target.exists():
        raise RelayError("Evidence already exists; choose a new run copy, never overwrite evidence")
    files, exclusions = frozen_files(launch)
    prompts, trajectories, sources = collect(run, launch)
    harness_raw = [(str(path.relative_to(launch)), path.read_bytes()) for path in files]
    prompt_raw = encoded(prompts)
    # Infer identities from observed run material, not synthetic usernames in frozen
    # unit tests. All frozen file contents still receive path/credential redaction.
    corpus = [prompt_raw]
    corpus.extend(path.read_bytes() for path, _, _ in trajectories)
    runtime = run / "runtime-config.json"
    config = read_json(runtime) if runtime.is_file() else None
    sanitizer = Sanitizer(corpus, config=config)

    def clean(data: bytes, where: str) -> bytes:
        result = sanitizer.apply(data, where)
        hits = sanitizer.scan(result)
        if any(hits.values()):
            raise RelayError(
                f"Residual sensitive content in evidence category {where.split(':')[0]}"
            )
        return result

    trajectory_buffer, trajectory_sources = io.BytesIO(), []
    with gzip.GzipFile(fileobj=trajectory_buffer, mode="wb", mtime=0) as writer:
        for path, role, instance in trajectories:
            kept = dropped = 0
            for line, event in records(path):
                if isinstance(event, dict) and event.get("type") in DROPPED_EVENTS:
                    dropped += 1
                    continue
                payload = {"role": role, "instance": instance, "source_line": line, "event": event}
                writer.write(
                    clean(encoded(payload).replace(b"\n", b" ") + b"\n", "trajectory.jsonl.gz")
                )
                kept += 1
            trajectory_sources.append(
                {
                    "source": str(path.relative_to(run)),
                    "role": role,
                    "instance": instance,
                    "source_sha256": sha256(path),
                    "source_bytes": path.stat().st_size,
                    "records_kept": kept,
                    "records_dropped": dropped,
                }
            )
    archive_buffer, members = io.BytesIO(), []
    with zipfile.ZipFile(archive_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in harness_raw:
            safe_name = clean(name.encode(), "harness.zip:member_names").decode()
            if safe_name in members:
                raise RelayError("Redacted archive member names collide")
            archive.writestr(safe_name, clean(raw, "harness.zip:" + safe_name))
            members.append(safe_name)
    artifacts = {
        "trajectory.jsonl.gz": trajectory_buffer.getvalue(),
        "prompts.json": clean(prompt_raw, "prompts.json"),
        "harness.zip": archive_buffer.getvalue(),
    }
    # Second pass over the actual exported representation, including container contents.
    final_payloads = [gzip.decompress(artifacts["trajectory.jsonl.gz"]), artifacts["prompts.json"]]
    with zipfile.ZipFile(io.BytesIO(artifacts["harness.zip"])) as archive:
        final_payloads.extend(
            name.encode() + b"\n" + archive.read(name) for name in archive.namelist()
        )
    remaining = Counter()
    for data in final_payloads:
        remaining.update(sanitizer.scan(data))
    if any(remaining.values()):
        raise RelayError("Final full-content rescan failed; no output written")
    # Check readability before creating evidence/.
    json.loads(artifacts["prompts.json"])
    for line in final_payloads[0].splitlines():
        json.loads(line)
    manifest = {
        "created_utc": utc_now(),
        "run_id": run.parent.name,
        "framework": prompts["framework"],
        "models": {role: info["model_config"] for role, info in prompts["roles"].items()},
        "kinds": {
            "trajectory": "trajectory.jsonl.gz",
            "prompts": "prompts.json",
            "harness": "harness.zip",
        },
        "trajectory": {
            "ordering": "instance path, then original line order; source_line preserves provenance",
            "dropped_event_types": sorted(DROPPED_EVENTS),
            "sources": trajectory_sources,
            "records_kept": sum(item["records_kept"] for item in trajectory_sources),
            "records_dropped": sum(item["records_dropped"] for item in trajectory_sources),
        },
        "prompt_counts": {
            "roles": len(prompts["roles"]),
            "instances": len(prompts["instances"]),
            "host_messages": len(prompts["host_messages"]),
            "session_prompts": len(prompts["session_prompts"]),
        },
        "raw_sources": sources,
        "frozen_sources": {
            name: {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
            for name, raw in harness_raw
        },
        "harness": {
            "members": len(members),
            "exclusions": exclusions,
            "scope": (
                "Frozen source tree, launch/configuration, task contract, input texts "
                "and baseline text source only; no data matrices or binary baseline arrays. "
                "Privacy-redacted copies may not be executable; frozen originals unchanged."
            ),
        },
        "evidence_files": {
            name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in artifacts.items()
        },
    }
    # Sanitize provenance too; no original identifiers/secret labels are recorded.
    manifest = json.loads(clean(encoded(manifest), "manifest.json"))
    totals = Counter()
    for counts in sanitizer.redactor.counts.values():
        totals.update(counts)
    manifest["redactions"] = {
        "counts": dict(sorted(totals.items())),
        "per_file": sanitizer.redactor.counts,
        "note": (
            "Categories and occurrence counts only; originals unchanged. "
            "Same category uses the same placeholder."
        ),
    }
    manifest["scan"] = {
        "remaining_hits": dict(remaining),
        "scope": (
            "All decompressed payloads, ZIP member names and manifest; shared "
            "secret scanner also applied to all four final files."
        ),
        "payloads_checked": len(final_payloads) + 1,
    }
    artifacts["manifest.json"] = encoded(manifest)
    if any(sanitizer.scan(artifacts["manifest.json"]).values()):
        raise RelayError("Residual sensitive content in manifest")
    if any(len(data) > LIMIT for data in artifacts.values()):
        raise RelayError("Evidence file exceeds shared LIMIT; no output written")
    if sum(map(len, artifacts.values())) > TEAM_LIMIT:
        raise RelayError("Evidence exceeds shared TEAM_LIMIT; no output written")
    target.mkdir(mode=0o700)
    for name, data in artifacts.items():
        with (target / name).open("xb") as writer:
            writer.write(data)
        check_secrets(target / name, SECRET_FILES, config=config)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--launch", type=Path, required=True)
    args = parser.parse_args()
    manifest = package(args.run, args.launch)
    print(
        json.dumps(
            {
                "files": {
                    path.name: path.stat().st_size
                    for path in sorted((args.run / "evidence").iterdir())
                },
                "trajectory": {
                    key: manifest["trajectory"][key] for key in ("records_kept", "records_dropped")
                },
                "prompts": manifest["prompt_counts"],
                "harness_members": manifest["harness"]["members"],
                "redactions": manifest["redactions"]["counts"],
                "scan": manifest["scan"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
