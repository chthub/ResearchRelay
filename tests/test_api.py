import dataclasses
import gzip
import hashlib
from unittest.mock import MagicMock

import pytest
from vec_tools import api
from vec_tools.baseline import copy_last
from vec_tools.cli import dispatch, parser
from vec_tools.contract import Panel

from researchrelay.common import RelayError


def test_missing_key_never_requests(monkeypatch):
    monkeypatch.delenv("VE_CHALLENGE_API_KEY", raising=False)
    called = MagicMock()
    monkeypatch.setattr(api, "session", called)
    with pytest.raises(RelayError, match="VE_CHALLENGE_API_KEY"):
        api.api_json("/challenge/data/manifest", authenticated=True)
    called.assert_not_called()


def test_redirects_refused_and_no_signed_url_in_error():
    client = MagicMock()
    client.request.return_value.status_code = 302
    with pytest.raises(RelayError, match="HTTP 302") as error:
        api.get_response(client, "GET", "https://storage.example/?private-token=secret")
    assert "private-token" not in str(error.value)
    assert client.request.call_args.kwargs["allow_redirects"] is False


def test_manifest_schema():
    entries = api.manifest_entries({"groups": [{"files": [{"key": "exact/a.h5ad"}]}]})
    assert entries == [{"key": "exact/a.h5ad"}]


def test_download_checks_key_and_never_forwards_bearer(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "list_data", lambda: [{"key": "exact/a.h5ad"}])
    monkeypatch.setattr(api, "api_json", lambda *a, **kw: {"url": "https://storage.example/file"})
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_content.return_value = [b"not real data, transport test only"]
    received = []

    def fake_request(client, method, url, **kwargs):
        received.append((url, kwargs))
        return response

    monkeypatch.setattr(api, "get_response", fake_request)
    result = api.download("exact/a.h5ad", tmp_path / "data.h5ad")
    assert result["official_checksum_verified"] is False
    assert "headers" not in received[0][1]
    assert "url" not in result
    with pytest.raises(RelayError, match="uniquely match"):
        api.download("guessed", tmp_path / "other.h5ad")


def test_download_bad_checksum_leaves_no_output(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "list_data", lambda: [{"key": "a", "sha256": "0" * 64}])
    monkeypatch.setattr(api, "api_json", lambda *a, **kw: {"url": "https://storage.example/file"})
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_content.return_value = [b"bad"]
    monkeypatch.setattr(api, "get_response", lambda *a, **kw: response)
    output = tmp_path / "data.h5ad"
    with pytest.raises(RelayError, match="SHA-256"):
        api.download("a", output)
    assert not output.exists()
    assert not output.with_suffix(".h5ad.part").exists()


def test_synthetic_upload_rejected_before_network(fixture_dir, tmp_path, monkeypatch):
    panel = Panel.load(fixture_dir, "T1:mock")
    output = tmp_path / "pred.h5ad"
    copy_last(fixture_dir / "synthetic.h5ad", output, panel, normalization="log1p_normalized")
    network = MagicMock()
    monkeypatch.setattr(api, "api_json", network)
    with pytest.raises(RelayError, match="Synthetic"):
        api.format_check(output, panel)
    network.assert_not_called()


def test_official_requires_explicit_approval_without_network(monkeypatch):
    network = MagicMock()
    monkeypatch.setattr(api, "submit_scored", network)
    monkeypatch.setattr(api, "format_check", network)
    args = parser().parse_args(
        [
            "submit",
            "--official",
            "--input",
            "anything",
            "--board",
            "T1:val",
            "--panel-dir",
            "anything",
        ]
    )
    with pytest.raises(RelayError, match="--approve-sha256"):
        dispatch(args)
    network.assert_not_called()


@pytest.fixture(autouse=True)
def isolate_scan_inputs(isolated_secret_scan, monkeypatch):
    monkeypatch.setattr(api, "SECRET_FILES", {})


@pytest.mark.parametrize("mode", ["short", "interrupted", "output_race", "part_race"])
def test_download_failures_do_not_publish_or_overwrite(tmp_path, monkeypatch, mode):
    import requests

    output = tmp_path / "data.h5ad"
    monkeypatch.setattr(api, "list_data", lambda: [{"key": "a", "bytes": 10}])
    monkeypatch.setattr(api, "api_json", lambda *a, **kw: {"url": "https://storage.example/file"})
    response = MagicMock()
    response.__enter__.return_value = response

    def chunks(*args):
        if mode == "interrupted":
            yield b"abc"
            raise requests.ConnectionError("signed_url=NEVER_PRINT_THIS")
        if mode == "output_race":
            output.write_bytes(b"existing-user-file")
            yield b"0123456789"
        else:
            yield b"abc"

    response.iter_content.side_effect = chunks
    temporary = output.with_suffix(".h5ad.part")

    def get_response(*args, **kwargs):
        if mode == "part_race":
            temporary.write_bytes(b"other download")
        return response

    monkeypatch.setattr(api, "get_response", get_response)
    expected = FileExistsError if mode in {"output_race", "part_race"} else RelayError
    with pytest.raises(expected) as error:
        api.download("a", output)
    assert "NEVER_PRINT_THIS" not in str(error.value)
    if mode == "output_race":
        assert output.read_bytes() == b"existing-user-file"
    else:
        assert not output.exists()
    if mode == "part_race":
        assert temporary.read_bytes() == b"other download"
    else:
        assert not temporary.exists()


def test_storage_session_has_no_ambient_auth():
    with api.session() as client:
        assert client.trust_env is False
        assert "Authorization" not in client.headers


QUOTA = {
    "daily": {"T1": {"used": 0, "limit": 8, "uploads": 0, "upload_limit": 20}},
    "official_per_board": None,
}


def real_looking(fixture_dir, tmp_path, monkeypatch, *, boards=("T1:val",), quota=None):
    """Non-mock panel + validate() stub; every network entry point is replaced."""
    panel = dataclasses.replace(Panel.load(fixture_dir, "T1:mock"), board="T1:val")
    output = tmp_path / "pred.h5ad"
    output.write_bytes(b"transport test bytes, not a prediction")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    monkeypatch.setattr(api, "validate", lambda path, p: {"synthetic": False, "sha256": digest})
    monkeypatch.setenv("VE_CHALLENGE_API_KEY", "test-key-not-real-0000")
    reads = []

    def fake_json(path, *, authenticated=False, params=None):
        reads.append((path, authenticated))
        if path == "/challenge/boards":
            return {"boards": [{"key": key} for key in boards]}
        if path == "/challenge/integration/quota":
            return QUOTA if quota is None else quota
        raise AssertionError(path)

    monkeypatch.setattr(api, "api_json", fake_json)
    posts = []

    def fake_request(client, method, url, **kwargs):
        posts.append((method, url, kwargs))
        response = MagicMock()
        response.__enter__.return_value = response
        response.json.return_value = {
            "id": "sub-123",
            "status": "awaiting_evidence",
            "task": "T1",
            "bundle_key": "T1:val",
            "sha256": digest,
            "problems": [],
            "used_credit": False,
            "upload_url": "https://storage.example/?sig=NEVER_KEEP",
            "member_id": "private-member",
        }
        return response

    monkeypatch.setattr(api, "get_response", fake_request)
    monkeypatch.setattr(api, "session", MagicMock())
    return panel, output, digest, reads, posts


def submit(panel, output, approved):
    return api.submit_scored(
        output, panel, approved_sha256=approved, agent_framework="custom", agent_model="m"
    )


def test_scored_upload_rejects_sha_mismatch_before_network(fixture_dir, tmp_path, monkeypatch):
    panel, output, _, reads, posts = real_looking(fixture_dir, tmp_path, monkeypatch)
    with pytest.raises(RelayError, match="approved digest"):
        submit(panel, output, "0" * 64)
    with pytest.raises(RelayError, match="64-hex"):
        submit(panel, output, "abc")
    assert reads == [] and posts == []


def test_scored_upload_rejects_synthetic_before_network(fixture_dir, tmp_path, monkeypatch):
    panel = Panel.load(fixture_dir, "T1:mock")
    output = tmp_path / "pred.h5ad"
    copy_last(fixture_dir / "synthetic.h5ad", output, panel, normalization="log1p_normalized")
    network = MagicMock()
    monkeypatch.setattr(api, "api_json", network)
    monkeypatch.setattr(api, "get_response", network)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    with pytest.raises(RelayError, match="Synthetic"):
        submit(panel, output, digest)
    network.assert_not_called()


def test_scored_upload_rejects_inactive_board(fixture_dir, tmp_path, monkeypatch):
    panel, output, digest, reads, posts = real_looking(
        fixture_dir, tmp_path, monkeypatch, boards=("T1:test",)
    )
    with pytest.raises(RelayError, match="no longer active"):
        submit(panel, output, digest)
    assert reads == [("/challenge/boards", False)]
    assert posts == []


@pytest.mark.parametrize(
    "quota",
    [
        {"daily": {"T1": {"used": 8, "limit": 8, "uploads": 0, "upload_limit": 20}}},
        {"daily": {"T1": {"used": 0, "limit": 8, "uploads": 20, "upload_limit": 20}}},
        {"daily": {}},
        {**QUOTA, "official_per_board": {"T1:test": 2}},
    ],
)
def test_scored_upload_refuses_without_quota(fixture_dir, tmp_path, monkeypatch, quota):
    panel, output, digest, _, posts = real_looking(fixture_dir, tmp_path, monkeypatch, quota=quota)
    with pytest.raises(RelayError, match="[Qq]uota|budget"):
        submit(panel, output, digest)
    assert posts == []


def test_scored_upload_success_keeps_only_whitelisted_fields(fixture_dir, tmp_path, monkeypatch):
    panel, output, digest, reads, posts = real_looking(fixture_dir, tmp_path, monkeypatch)
    result = api.submit_scored(
        output,
        panel,
        approved_sha256=digest.upper(),
        agent_framework="custom",
        agent_model="glm-local/glm-5.3-flash-local",
    )
    assert reads == [("/challenge/boards", False), ("/challenge/integration/quota", True)]
    assert result["submission"] == {
        "id": "sub-123",
        "status": "awaiting_evidence",
        "task": "T1",
        "bundle_key": "T1:val",
        "sha256": digest,
        "problems": [],
        "used_credit": False,
    }
    assert result["server_sha256_matches"] and result["bundle_key_matches"]
    assert "NEVER_KEEP" not in str(result) and "private-member" not in str(result)
    ((method, url, kwargs),) = posts
    assert (method, url) == ("POST", "https://api.virtualembryo.ai/challenge/submissions")
    fields = dict(kwargs["data"].fields)
    assert fields["format_only"] == "false"
    assert fields["agent_framework"] == "custom"
    assert fields["agent_model"] == "glm-local/glm-5.3-flash-local"
    assert fields["task"] == "T1" and "file" in fields and "model" not in fields
    assert kwargs["headers"]["Idempotency-Key"] == f"vec-T1:val-{digest}"


def test_cli_official_routes_to_scored_upload(monkeypatch, fixture_dir):
    scored = MagicMock(return_value={"submission": {"id": "x"}})
    monkeypatch.setattr(api, "submit_scored", scored)
    monkeypatch.setattr(api, "format_check", MagicMock(side_effect=AssertionError))
    args = parser().parse_args(
        [
            "submit",
            "--official",
            "--input",
            "pred.h5ad",
            "--board",
            "T1:mock",
            "--panel-dir",
            str(fixture_dir),
            "--approve-sha256",
            "a" * 64,
            "--agent-framework",
            "custom",
            "--agent-model",
            "m",
        ]
    )
    dispatch(args)
    assert scored.call_args.kwargs["approved_sha256"] == "a" * 64
    assert scored.call_args.kwargs["agent_model"] == "m"


def evidence_mocks(monkeypatch, requirements=None):
    monkeypatch.setenv("VE_CHALLENGE_API_KEY", "test-key-not-real-0000")
    reads = []

    def fake_json(path, *, authenticated=False, params=None):
        reads.append(path)
        return {"max_bytes": 200_000_000} if requirements is None else requirements

    monkeypatch.setattr(api, "api_json", fake_json)
    posts = []

    def fake_request(client, method, url, **kwargs):
        posts.append((method, url, kwargs))
        response = MagicMock()
        response.__enter__.return_value = response
        response.json.return_value = {
            "kinds": ["trajectory"],
            "needs_kinds": 1,
            "needs_kind": "",
            "has_required_kind": True,
            "queued": False,
            "files": [{"url": "https://storage.example/?sig=NEVER_KEEP"}],
        }
        return response

    monkeypatch.setattr(api, "get_response", fake_request)
    monkeypatch.setattr(api, "session", MagicMock())
    return reads, posts


@pytest.mark.parametrize("kind", ["trace", "TRAJECTORY", "", "../harness"])
def test_evidence_kind_must_be_official(tmp_path, monkeypatch, kind):
    reads, posts = evidence_mocks(monkeypatch)
    path = tmp_path / "trajectory.jsonl.gz"
    path.write_bytes(gzip.compress(b"{}\n"))
    with pytest.raises(RelayError, match="kind must be one of"):
        api.upload_evidence("sub-123", kind, path)
    assert reads == [] and posts == []
    with pytest.raises(SystemExit):
        parser().parse_args(["evidence-upload", "--submission", "s", "--kind", kind, "--file", "f"])


def test_evidence_oversize_rejected_before_network(tmp_path, monkeypatch):
    reads, posts = evidence_mocks(monkeypatch)
    path = tmp_path / "harness.zip"
    with path.open("wb") as handle:
        handle.truncate(200_000_001)  # Sparse file; no 200 MB of real data written.
    with pytest.raises(RelayError, match="200 MB"):
        api.upload_evidence("sub-123", "harness", path)
    assert reads == [] and posts == []


def test_evidence_server_max_bytes_respected(tmp_path, monkeypatch):
    reads, posts = evidence_mocks(monkeypatch, requirements={"max_bytes": 2})
    path = tmp_path / "prompts.json"
    path.write_text("{}\n")
    with pytest.raises(RelayError, match="max_bytes"):
        api.upload_evidence("sub-123", "prompts", path)
    assert reads == ["/challenge/teams/evidence/sub-123"] and posts == []


def test_evidence_secret_inside_gzip_blocks_upload(tmp_path, monkeypatch):
    reads, posts = evidence_mocks(monkeypatch)
    path = tmp_path / "trajectory.jsonl.gz"
    path.write_bytes(gzip.compress(b'{"leak": "test-key-not-real-0000"}\n'))
    with pytest.raises(RelayError, match="Potential secret"):
        api.upload_evidence("sub-123", "trajectory", path)
    assert reads == [] and posts == []


def test_evidence_bad_submission_id_rejected(tmp_path, monkeypatch):
    reads, posts = evidence_mocks(monkeypatch)
    path = tmp_path / "prompts.json"
    path.write_text("{}\n")
    with pytest.raises(RelayError, match="Submission id"):
        api.upload_evidence("../me", "prompts", path)
    assert reads == [] and posts == []


def test_evidence_success_keeps_only_whitelisted_fields(tmp_path, monkeypatch):
    reads, posts = evidence_mocks(monkeypatch)
    path = tmp_path / "trajectory.jsonl.gz"
    path.write_bytes(gzip.compress(b'{"type": "message"}\n'))
    result = api.upload_evidence("sub-123", "trajectory", path, note="full trace")
    assert reads == ["/challenge/teams/evidence/sub-123"]
    ((method, url, kwargs),) = posts
    assert (method, url) == (
        "POST",
        "https://api.virtualembryo.ai/challenge/teams/evidence/sub-123",
    )
    fields = dict(kwargs["data"].fields)
    assert fields["kind"] == "trajectory" and fields["note"] == "full trace" and "file" in fields
    assert result["server"] == {
        "kinds": ["trajectory"],
        "needs_kinds": 1,
        "needs_kind": "",
        "has_required_kind": True,
        "queued": False,
    }
    assert "NEVER_KEEP" not in str(result)
    assert result["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_evidence_missing_key_never_requests(tmp_path, monkeypatch):
    reads, posts = evidence_mocks(monkeypatch)
    monkeypatch.delenv("VE_CHALLENGE_API_KEY")
    path = tmp_path / "prompts.json"
    path.write_text("{}\n")
    with pytest.raises(RelayError, match="VE_CHALLENGE_API_KEY"):
        api.upload_evidence("sub-123", "prompts", path)
    assert reads == [] and posts == []
