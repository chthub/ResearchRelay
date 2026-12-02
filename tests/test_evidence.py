import json

import pytest

from researchrelay.common import RelayError
from researchrelay.evidence import check_secrets

pytestmark = pytest.mark.usefixtures("isolated_secret_scan")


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
