import getpass
import gzip
import json
import zipfile

import pytest
from vec_tools import evidence as vec_evidence
from vec_tools.evidence import package

from researchrelay.common import RelayError, write_json
from researchrelay.evidence import check_secrets


@pytest.fixture(autouse=True)
def isolate_evidence_files(isolated_secret_scan, monkeypatch):
    monkeypatch.setattr(vec_evidence, "SECRET_FILES", {})

# The single-run start message that evidence packaging expects after the task prompt.
START_MESSAGE = "Begin the task described in the system prompt. The same text is in /task.md."


def jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def agent_run(tmp_path):
    run = tmp_path / "agent-test"
    for folder in ("work", "harness", "pi-home/sessions", "logs"):
        (run / folder).mkdir(parents=True)
    write_json(
        run / "config.json",
        {"provider": "glm-local", "model": "glm", "mode": "debug", "network": "logged_proxy"},
    )
    write_json(run / "result.json", {"candidate": False, "execution_ok": True})
    (run / "task.md").write_text("TASK")
    write_json(run / "harness/manifest.json", {"git_head": "abc"})
    write_json(run / "pi-home/models.json", {"providers": {}})
    assistant = {
        "role": "assistant",
        "provider": "glm-local",
        "model": "glm",
        "content": [
            {
                "type": "toolCall",
                "id": "c1",
                "name": "bash",
                "arguments": {"command": "curl -O https://example.org/atlas_E10.5.h5ad"},
            }
        ],
    }
    jsonl(
        run / "pi-home/sessions/s.jsonl",
        [
            {"type": "message", "message": {"role": "system", "sections": {"preamble": "SYS"}}},
            {"type": "message", "message": {"role": "user", "content": "TASK"}},
            {"type": "message", "message": assistant},
        ],
    )
    jsonl(
        run / "logs/trajectory.jsonl",
        [
            {"type": "message_update", "message": {"partial": "x" * 1000}},
            {"type": "message_update", "message": {"partial": "y" * 1000}},
            {"type": "message_end", "message": assistant},
            {
                "type": "tool_execution_end",
                "toolName": "bash",
                "result": {"content": [{"type": "text", "text": "Successfully installed foo-1.2"}]},
            },
        ],
    )
    jsonl(
        run / "logs/network.jsonl",
        [
            {
                "host": "example.org",
                "port": 443,
                "status": "ok",
                "bytes_up": 1,
                "bytes_down": 5_000_000,
            }
        ],
    )
    (run / "work/method.md").write_text("METHOD")
    return run


def test_package_drops_only_streaming_updates(tmp_path):
    run = agent_run(tmp_path)
    manifest = package(run)
    with gzip.open(run / "evidence/trajectory.jsonl.gz", "rt") as handle:
        types = [json.loads(line)["type"] for line in handle]
    assert types == ["message_end", "tool_execution_end"]
    assert manifest["trajectory"]["records_dropped"] == 2
    assert manifest["eligible_for_submission"] is False
    assert set(manifest["kinds"].values()) <= {p.name for p in (run / "evidence").iterdir()}
    prompts = json.loads((run / "evidence/prompts.json").read_text())
    assert prompts["initial_task"] == "TASK"
    assert "work/method.md" in manifest["research_files"]


def test_package_records_missing_result(tmp_path):
    run = agent_run(tmp_path)
    (run / "result.json").unlink()
    manifest = package(run)
    assert manifest["result_json"].startswith("absent")
    assert manifest["eligible_for_submission"] is False
    with zipfile.ZipFile(run / "evidence/harness.zip") as archive:
        assert "result.json" not in archive.namelist()


def test_package_refuses_secrets(tmp_path, monkeypatch):
    run = agent_run(tmp_path)
    monkeypatch.setenv("RELAY_GLM_TOKEN", "glm-secret-value-123456")
    (run / "work/notes.md").write_text("leaked glm-secret-value-123456")
    with pytest.raises(RelayError, match="secret"):
        package(run)


def test_package_redacts_known_secrets_on_request(tmp_path, monkeypatch):
    run = agent_run(tmp_path)
    secret = "glm-secret-value-123456"
    monkeypatch.setenv("RELAY_GLM_TOKEN", secret)
    login = getpass.getuser()
    notes = f"ps shows --setenv RELAY_GLM_TOKEN {secret} /users/{login}/x"
    (run / "work/notes.md").write_text(notes)
    raw = run / "logs/trajectory.jsonl"
    with raw.open("a") as handle:
        handle.write(json.dumps({"type": "tool_execution_end", "result": secret}) + "\n")
    before = raw.read_bytes()
    manifest = package(run, redact=True)
    assert raw.read_bytes() == before
    trajectory = gzip.decompress((run / "evidence/trajectory.jsonl.gz").read_bytes())
    assert secret.encode() not in trajectory and b"<REDACTED:RELAY_GLM_TOKEN>" in trajectory
    with zipfile.ZipFile(run / "evidence/harness.zip") as archive:
        assert b"<REDACTED:RELAY_GLM_TOKEN>" in archive.read("work/notes.md")
    counts = manifest["redactions"]["counts"]
    assert counts["trajectory.jsonl.gz"] == {"RELAY_GLM_TOKEN": 1}
    assert counts["harness.zip:work/notes.md"] == {"RELAY_GLM_TOKEN": 1, "LOGIN_NAME": 1}


def test_check_secrets_skips_encrypted_reasoning_but_not_plain_text(tmp_path):
    blob = "gAAAA" + "x" * 5000 + "sk-" + "A" * 30
    signature = json.dumps({"type": "reasoning", "encrypted_content": blob})
    path = tmp_path / "trajectory.jsonl"
    path.write_text(json.dumps({"message": {"thinkingSignature": signature}}) + "\n")
    check_secrets(path)
    path.write_text(json.dumps({"message": {"text": "sk-" + "A" * 30}}) + "\n")
    with pytest.raises(RelayError, match="Potential secret"):
        check_secrets(path)


def test_deepseek_key_file_is_a_scanned_secret():
    from researchrelay import evidence
    from researchrelay.providers import deepseek

    assert deepseek.key_file() in evidence.secret_files()


def test_anthropic_key_file_is_a_scanned_secret(tmp_path, monkeypatch):
    from researchrelay import evidence
    from researchrelay.providers import claude

    key_file = str(tmp_path / "claude-key")
    monkeypatch.setenv(claude.KEY_FILE_ENV, key_file)
    assert evidence.secret_files()[key_file] == "ANTHROPIC_API_KEY"


def test_package_checks_task_reached_the_system_prompt(tmp_path):
    run = agent_run(tmp_path)
    (run / "task.md").write_text("# Task\nPredict E9.5.\n")
    delivery = {"system_prompt": "/task.md", "start_message": START_MESSAGE}
    write_json(run / "logs/execution.json", {"task_delivery": delivery})
    system = {
        "role": "system",
        "content": "",
        "sections": {
            "preamble": "SYS",
            "addendum": "<addendum>\n# Task\nPredict E9.5.\n\n</addendum>",
        },
    }
    start = {"role": "user", "content": [{"type": "text", "text": START_MESSAGE}]}
    jsonl(
        run / "pi-home/sessions/s.jsonl",
        [{"type": "message", "message": system}, {"type": "message", "message": start}],
    )
    package(run)
    prompts = json.loads((run / "evidence/prompts.json").read_text())
    assert prompts["task_delivery"] == delivery
    assert [p["entry"]["message"] for p in prompts["session_prompts"]] == [system, start]
    other = agent_run(tmp_path / "other")
    write_json(other / "logs/execution.json", {"task_delivery": delivery})
    with pytest.raises(RelayError, match="system prompt"):
        package(other)
