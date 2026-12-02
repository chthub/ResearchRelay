"""Offline synthetic generic evidence: no model, API, credentials or truth data."""

import gzip
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

from researchrelay.common import RelayError, sha256
from researchrelay.harness.task import RESPONSE_FIELDS

SPEC = importlib.util.spec_from_file_location(
    "vec_generic_evidence", Path(__file__).parents[2] / "examples/vec/evidence.py"
)
assert SPEC and SPEC.loader
EVIDENCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVIDENCE)


@pytest.fixture(autouse=True)
def isolate_evidence_files(isolated_secret_scan, monkeypatch):
    monkeypatch.setattr(EVIDENCE, "SECRET_FILES", {})


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value))


def jsonl(path, entries):
    put(path, "".join(json.dumps(entry) + "\n" for entry in entries))


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.setattr(
        EVIDENCE, "known_secrets", lambda *_, **__: [b"synthetic-secret-value-123456"]
    )
    launch, run = tmp_path / "launch", tmp_path / "run-123/run"
    put(
        launch / "runtime.template.json",
        {
            "provider": "provider",
            "model": "worker-model",
            "thinking": "max",
            "roles": {"planner": {"model": "planner-model", "thinking": "high"}},
        },
    )
    put(
        launch / "task/task.json",
        {
            "instructions": "Initial assignment",
            "role_instructions": {"worker": "Worker guidance"},
        },
    )
    for name in ("launch.py", "deployment.json", "README.md"):
        put(launch / name, "{}")
    put(launch / "source/config/harness-roles/common.md", "COMMON")
    for role in RESPONSE_FIELDS:
        put(launch / f"source/config/harness-roles/{role}.md", role.upper())
    put(launch / "source/main.py", "print('orchestration')")
    put(launch / "task/baseline/predict.py", "# prediction source")
    put(launch / "task/baseline/large.npz", "DO NOT INCLUDE")
    put(launch / "input-texts/task/README.md", "Public documentation")
    put(launch / "input-texts/task/matrix.h5ad", "DO NOT INCLUDE")
    put(launch / "source/auth.json", "DO NOT READ")
    private = tmp_path / "do-not-read"
    private.write_text("DO NOT READ")
    (launch / "source/private-link").symlink_to(private)
    messages = []
    for role, instance in (("planner", "planner"), ("worker", "worker-1"), ("worker", "worker-2")):
        agent = run / "agents" / instance
        put(agent / "host/role.json", {"role": role})
        put(agent / "host/prompt.md", f"COMMON\n\n{role.upper()}")
        jsonl(
            agent / "host/request.jsonl", [{"task": "Actual assignment"}, {"repair": "Fix check"}]
        )
        jsonl(
            agent / "logs/trajectory.jsonl",
            [
                {"type": "message_update", "partial": "redundant"},
                {"type": "message_end", "message": {"role": "assistant", "content": "Decision"}},
                {"type": "tool_execution_end", "result": "Observed result"},
            ],
        )
        messages.append(
            {
                "type": "host_message",
                "role": role,
                "instance": instance,
                "system_prompt": f"COMMON\n\n{role.upper()}",
                "message": "Read task request",
                "request": {"repair": "Fix check"},
            }
        )
    jsonl(
        run / "events.jsonl",
        messages
        + [
            {
                "type": "model_request",
                "role": "planner",
                "provider": "provider",
                "model": "planner-model",
            },
            {"type": "model_request", "role": "planner", "provider": None, "model": None},
        ],
    )
    put(run / "result.json", {"status": "completed"})
    jsonl(
        run / "sessions/planner/s.jsonl",
        [
            {"type": "message", "message": {"role": "user", "content": "Actual user prompt"}},
            {"type": "thinking_level_change", "thinkingLevel": "high"},
            {"type": "custom_message", "message": "context update"},
        ],
    )
    return run, launch


def payloads(run):
    folder = run / "evidence"
    result = [
        gzip.decompress((folder / "trajectory.jsonl.gz").read_bytes()),
        (folder / "prompts.json").read_bytes(),
        (folder / "manifest.json").read_bytes(),
    ]
    with zipfile.ZipFile(folder / "harness.zip") as archive:
        result.extend(name.encode() + archive.read(name) for name in archive.namelist())
    return result


def test_frozen_source_excludes_declared_private_files(prepared):
    _, launch = prepared
    task = launch / "task/task.json"
    config = json.loads(task.read_text())
    config["evaluator"] = {
        "private_inputs": {"truth": str(launch.parent / "original/examples/task/private")}
    }
    put(task, config)
    private = launch / "source/examples/task/private/expected.txt"
    public = launch / "source/examples/task/public/notes.txt"
    put(private, "not-for-export")
    put(public, "public")
    files, counts = EVIDENCE.frozen_files(launch)
    assert private not in files and public in files
    assert counts["private_directory"] == 1


def test_merge_filter_prompts_and_provenance(prepared):
    run, launch = prepared
    originals = {
        path: sha256(path)
        for root in (run, launch)
        for path in root.rglob("*")
        if path.is_file() and not path.is_symlink()
    }
    manifest = EVIDENCE.package(run, launch)
    events = [
        json.loads(line)
        for line in gzip.decompress(
            (run / "evidence/trajectory.jsonl.gz").read_bytes()
        ).splitlines()
    ]
    assert len(events) == 6
    assert {entry["instance"] for entry in events} == {"planner", "worker-1", "worker-2"}
    assert {entry["event"]["type"] for entry in events} == {"message_end", "tool_execution_end"}
    assert manifest["trajectory"]["records_dropped"] == 3
    for source in manifest["trajectory"]["sources"]:
        assert source["source_sha256"] == originals[run / source["source"]]
    prompts = json.loads((run / "evidence/prompts.json").read_bytes())
    assert prompts["roles"]["planner"]["model_config"]["model"] == "planner-model"
    assert prompts["roles"]["worker"]["model_config"]["thinking"] == "max"
    assert prompts["roles"]["worker"]["role_instruction"] == "Worker guidance"
    assert prompts["model_records_missing_provider_or_model"] == 1
    assert len(prompts["observed_models"]) == 1
    assert len(prompts["host_messages"]) == 3
    assert len(prompts["session_prompts"]) == 3
    assert prompts["instances"]["worker-1"]["request_records"][1] == {"repair": "Fix check"}
    with zipfile.ZipFile(run / "evidence/harness.zip") as archive:
        assert "task/baseline/predict.py" in archive.namelist()
        assert "input-texts/task/README.md" in archive.namelist()
        assert not any(
            name.endswith((".npz", ".h5ad", "auth.json", "private-link"))
            for name in archive.namelist()
        )
    assert all(sha256(path) == digest for path, digest in originals.items())
    assert all(path.stat().st_size <= EVIDENCE.LIMIT for path in (run / "evidence").iterdir())
    assert manifest["scan"]["remaining_hits"] == {
        "known_secrets": 0,
        "secret_patterns": 0,
        "privacy": 0,
    }
    with pytest.raises(RelayError, match="already exists"):
        EVIDENCE.package(run, launch)


# A cluster project directory in the layout the VEC packer redacts (PROJECT_PATH). Assembled
# from parts so a repository scan for real host paths stays free of matches.
PROJECT_ID = "PAS" + "9999"
PROJECT_DIR = "/".join(["", "fs", "ess", PROJECT_ID, "privateuser", "work"])


def test_redaction_and_full_rescan(prepared):
    run, launch = prepared
    leaked = (
        "/users/GROUP999/privateuser/.pi/agent-alt/auth.json "
        f"{PROJECT_DIR} user@example.org privateuser "
        "team_id=abc-123 account=alpha synthetic-secret-value-123456 sk-" + "a" * 30
    )
    put(launch / "input-texts/task/notes.md", leaked)
    raw = run / "agents/planner/logs/trajectory.jsonl"
    with raw.open("a") as writer:
        writer.write(json.dumps({"type": "tool_execution_end", "result": leaked}) + "\n")
    manifest = EVIDENCE.package(run, launch)
    for category in (
        "HOME_PATH",
        "PROJECT_PATH",
        "ACCOUNT_DIRECTORY",
        "EMAIL",
        "USERNAME",
        "TEAM_IDENTIFIER",
        "ACCOUNT_LABEL",
        "KNOWN_SECRET",
        "SECRET_PATTERN",
    ):
        assert manifest["redactions"]["counts"][category] >= 2
    for data in payloads(run):
        for original in (
            b"privateuser",
            b"GROUP999",
            PROJECT_ID.encode(),
            b"agent-alt",
            b"user@example.org",
            b"abc-123",
            b"synthetic-secret-value-123456",
            b"sk-" + b"a" * 30,
        ):
            assert original not in data
    assert leaked in raw.read_text()


@pytest.mark.parametrize("team_id", [12345, "team-12345"])
def test_json_identifier_replacements_remain_readable(prepared, team_id):
    run, launch = prepared
    task = json.loads((launch / "task/task.json").read_bytes())
    task["instructions"] = json.dumps({"team_id": team_id, "account": "beta"})
    put(launch / "task/task.json", task)
    jsonl(run / "agents/planner/host/request.jsonl", [{"team_id": team_id, "account": "alpha"}])
    EVIDENCE.package(run, launch)
    prompts = json.loads((run / "evidence/prompts.json").read_bytes())
    assert prompts["instances"]["planner"]["request_records"][0] == {
        "team_id": "<TEAM_ID>",
        "account": "<ACCOUNT>",
    }
    assert json.loads(prompts["roles"]["planner"]["task_instructions"]) == {
        "team_id": "<TEAM_ID>",
        "account": "<ACCOUNT>",
    }


def test_opaque_reasoning_uses_shared_exception(monkeypatch):
    monkeypatch.setattr(
        EVIDENCE, "known_secrets", lambda *_, **__: [b"synthetic-secret-value-123456"]
    )
    sanitizer = EVIDENCE.Sanitizer([])
    data = json.dumps({"thinkingSignature": "a" * 200_000 + "sk-" + "a" * 30}).encode()
    assert json.loads(sanitizer.apply(data, "test")) == json.loads(data)
    assert not any(sanitizer.scan(data).values())
    data = json.dumps({"thinkingSignature": "synthetic-secret-value-123456"}).encode()
    assert b"synthetic-secret-value-123456" not in sanitizer.apply(data, "test")


def test_size_limit_writes_nothing(prepared, monkeypatch):
    run, launch = prepared
    monkeypatch.setattr(EVIDENCE, "LIMIT", 10)
    with pytest.raises(RelayError, match="LIMIT"):
        EVIDENCE.package(run, launch)
    assert not (run / "evidence").exists()


def test_actual_system_prompt_mismatch_is_rejected(prepared):
    run, launch = prepared
    put(run / "agents/planner/host/prompt.md", "Different source")
    with pytest.raises(RelayError, match="system prompt"):
        EVIDENCE.package(run, launch)
    assert not (run / "evidence").exists()


def test_malformed_line_preserved(prepared):
    run, launch = prepared
    with (run / "agents/planner/logs/trajectory.jsonl").open("a") as writer:
        writer.write("not JSON\n")
    EVIDENCE.package(run, launch)
    lines = gzip.decompress((run / "evidence/trajectory.jsonl.gz").read_bytes()).splitlines()
    assert any(json.loads(line)["event"]["type"] == "unparsed_line" for line in lines)


def test_sandbox_names_are_not_personal_identities(monkeypatch):
    monkeypatch.setattr(EVIDENCE, "known_secrets", lambda *_, **__: [])
    sanitizer = EVIDENCE.Sanitizer([b"/home/agent /home/session"])
    data = (
        b'{"session_prompts": [], "source": "src/researchrelay/session.py", "package": "pkg@1.2.3"}'
    )
    assert json.loads(sanitizer.apply(data, "test")) == json.loads(data)


def test_frozen_test_usernames_do_not_change_schema_keys(prepared):
    run, launch = prepared
    put(launch / "source/tests/example.py", "# /users/test/session\nsession = 1\n")
    manifest = EVIDENCE.package(run, launch)
    assert manifest["prompt_counts"]["session_prompts"] == 3
    prompts = json.loads((run / "evidence/prompts.json").read_bytes())
    assert len(prompts["session_prompts"]) == 3
    with zipfile.ZipFile(run / "evidence/harness.zip") as archive:
        assert b"session = 1" in archive.read("source/tests/example.py")


def test_system_prompt_projection_from_frozen_source(prepared):
    run, launch = prepared
    put(
        launch / "source/pi-extensions/harness-accounting/index.ts",
        """
export const RESEARCH_AGENT_PREAMBLE = "RESEARCH PREAMBLE";
pi.on("context_with_system", () => { const { docs, ...sections } = message.sections; });
""",
    )
    jsonl(
        run / "sessions/planner/system.jsonl",
        [
            {
                "type": "message",
                "message": {
                    "role": "system",
                    "sections": {
                        "preamble": "RAW PREAMBLE",
                        "docs": "HOST DOCS",
                        "addendum": "COMMON\n\nPLANNER",
                    },
                },
            }
        ],
    )
    EVIDENCE.package(run, launch)
    prompts = json.loads((run / "evidence/prompts.json").read_bytes())
    item = next(item for item in prompts["session_prompts"] if "system_prompt_sent" in item)
    assert item["entry"]["message"]["sections"]["preamble"] == "RAW PREAMBLE"
    assert item["system_prompt_sent"]["sections"] == [
        {"name": "preamble", "text": "RESEARCH PREAMBLE"},
        {"name": "addendum", "text": "COMMON\n\nPLANNER"},
    ]
