"""Official API client: no model calls; scored/evidence uploads only via explicit calls."""

from __future__ import annotations

import gzip
import hashlib
import os
import re
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import requests
from requests_toolbelt.multipart.encoder import MultipartEncoder

from researchrelay.common import RelayError, require_new, sha256, utc_now, write_json
from researchrelay.evidence import check_secrets
from researchrelay.host_timeouts import API_READ_SECONDS, NETWORK_CONNECT_SECONDS

from .contract import Panel, validate
from .evidence import LIMIT, SECRET_FILES

API = "https://api.virtualembryo.ai"
SITE = "https://virtualembryo.ai"
# Source: https://virtualembryo.ai/challenge/account/api-keys section 6 ("Supported kinds are
# trajectory (execution trace), prompts, harness (orchestration code) and other").
EVIDENCE_KINDS = ("trajectory", "prompts", "harness", "other")
# Upload response fields documented on the api-keys page sections 3 and 6; nothing else is kept.
SUBMISSION_FIELDS = (
    "id",
    "status",
    "task",
    "bundle_key",
    "phase",
    "bytes",
    "sha256",
    "problems",
    "used_credit",
)
EVIDENCE_FIELDS = ("kinds", "needs_kinds", "needs_kind", "has_required_kind", "queued", "note")
SUBMISSION_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
IDEMPOTENCY_KEY = re.compile(r"[A-Za-z0-9._:-]{1,128}")


class ApiError(RelayError):
    """Status-only API failure; never include authenticated response bodies or URLs."""

    def __init__(self, status: int):
        self.status = status
        super().__init__(f"HTTP {status}; no redirect/retry performed; inspect permissions/phase")


def api_key() -> str:
    key = os.environ.get("VE_CHALLENGE_API_KEY")
    if not key:
        raise RelayError("Set VE_CHALLENGE_API_KEY locally; never paste it into chat")
    return key


def session() -> requests.Session:
    client = requests.Session()
    # Avoid ~/.netrc credentials or ambient authentication on storage hosts.
    client.trust_env = False
    return client


def get_response(client: requests.Session, method: str, url: str, **kwargs) -> requests.Response:
    try:
        response = client.request(
            method,
            url,
            timeout=(NETWORK_CONNECT_SECONDS, API_READ_SECONDS),
            allow_redirects=False,
            **kwargs,
        )
    except requests.RequestException:
        raise RelayError("Network request failed; credentials and signed URLs withheld") from None
    if response.status_code >= 300:
        status = response.status_code
        response.close()
        raise ApiError(status)
    return response


def api_json(path: str, *, authenticated: bool = False, params: dict | None = None):
    if not path.startswith("/challenge/") or "://" in path:
        raise RelayError("Unsupported API path")
    headers = {}
    if authenticated:
        headers["Authorization"] = f"Bearer {api_key()}"
    with session() as client:
        with get_response(client, "GET", API + path, headers=headers, params=params) as response:
            return response.json()


def refresh_public(directory: Path) -> dict:
    """Use a new directory per fetch so earlier board contracts remain reproducible."""
    directory.mkdir(parents=True, exist_ok=False)
    for name in ("phase", "boards", "documents"):
        write_json(directory / f"{name}.json", api_json(f"/challenge/{name}"))
    hashes = {}
    with session() as client:
        with get_response(client, "GET", SITE + "/challenge/panels/index.json") as response:
            index = response.json()
        write_json(directory / "index.json", index)
        for record in index.values():
            name = record["genes_file"]
            if not re.fullmatch(r"[A-Za-z0-9_.-]+\.genes\.txt", name):
                raise RelayError("Unsafe panel filename in index")
            if name in hashes:
                continue
            with get_response(client, "GET", SITE + "/challenge/panels/" + name) as response:
                (directory / name).write_bytes(response.content)
            hashes[name] = sha256(directory / name)
    for board in index:
        Panel.load(directory, board)
    write_json(
        directory / "snapshot.json",
        {
            "retrieved_utc": utc_now(),
            "source": SITE + "/challenge/panels/index.json",
            "files": {p.name: sha256(p) for p in directory.iterdir() if p.is_file()},
        },
    )
    return {"directory": str(directory), "boards": list(index), "panels": hashes}


def manifest_entries(value) -> list[dict]:
    """Accept nested groups without guessing a downloadable key."""
    entries = []
    if isinstance(value, dict):
        if isinstance(value.get("key"), str):
            entries.append(value)
        else:
            for child in value.values():
                entries.extend(manifest_entries(child))
    elif isinstance(value, list):
        for child in value:
            entries.extend(manifest_entries(child))
    return entries


def list_data() -> list[dict]:
    records = manifest_entries(api_json("/challenge/data/manifest", authenticated=True))
    if not records:
        raise RelayError("Manifest schema not recognized; no downloads attempted")
    # Do not echo arbitrary authenticated responses, which may contain private URLs.
    allowed = {"key", "filename", "size", "bytes", "sha256", "task", "stage"}
    return [{k: v for k, v in entry.items() if k in allowed} for entry in records]


def download(key: str, output: Path) -> dict:
    require_new(output)
    require_new(output.with_suffix(output.suffix + ".source.json"))
    entries = list_data()
    matches = [entry for entry in entries if entry["key"] == key]
    if len(matches) != 1:
        raise RelayError("Download key must uniquely match the current authorized manifest")
    metadata = matches[0]
    link = api_json("/challenge/data/link", authenticated=True, params={"key": key})
    url = link.get("url", "")
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise RelayError("Storage URL must be HTTPS with no embedded credentials")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    require_new(temporary)
    try:
        # A NEW session with no Authorization. Refuse redirects rather than forwarding secrets.
        with session() as client:
            with get_response(client, "GET", url, stream=True) as response:
                with temporary.open("xb") as handle:
                    for block in response.iter_content(1024 * 1024):
                        handle.write(block)
        expected_bytes = metadata.get("bytes")
        if isinstance(expected_bytes, int) and expected_bytes != temporary.stat().st_size:
            raise RelayError("Downloaded size differs from the authorized manifest")
        expected = metadata.get("sha256") or link.get("sha256")
        digest = sha256(temporary)
        if expected is not None and expected != digest:
            raise RelayError("Downloaded file does not match official SHA-256")
        if not temporary.stat().st_size:
            raise RelayError("Empty download")
        # Hard-link publication fails if output appeared while downloading; never overwrite it.
        os.link(temporary, output)
    except requests.RequestException:
        raise RelayError(
            "Download stream interrupted; private URL withheld; no retry performed"
        ) from None
    finally:
        temporary.unlink(missing_ok=True)
    receipt = {
        "retrieved_utc": utc_now(),
        "source": "official authorized manifest/link",
        "key": key,
        "sha256": digest,
        "official_checksum_verified": expected is not None,
        "bytes": output.stat().st_size,
    }
    write_json(output.with_suffix(output.suffix + ".source.json"), receipt)
    return receipt


def board_fields(panel: Panel) -> dict[str, str]:
    fields = {"task": panel.board.split(":")[0]}
    if fields["task"] == "T2":
        fields["setting"] = panel.board.split(":")[1]
        fields["mode"] = "extrap" if "extrap" in panel.board else "interp"
    return fields


def require_real_active(report: dict, panel: Panel) -> None:
    if report["synthetic"] or ":mock" in panel.board:
        raise RelayError("Synthetic fixtures may never be uploaded to the competition")
    boards = api_json("/challenge/boards")
    if panel.board not in {board["key"] for board in boards["boards"]}:
        raise RelayError("Board is no longer active; refresh phase/panel before uploading")


def format_check(path: Path, panel: Panel) -> dict:
    report = validate(path, panel)
    require_real_active(report, panel)
    key = api_key()
    fields = {**board_fields(panel), "format_only": "true"}
    with path.open("rb") as handle, session() as client:
        multipart = MultipartEncoder(
            fields={
                **fields,
                "file": (path.name, handle, "application/octet-stream"),
            }
        )
        with get_response(
            client,
            "POST",
            API + "/challenge/submissions",
            data=multipart,
            headers={"Authorization": f"Bearer {key}", "Content-Type": multipart.content_type},
        ) as response:
            result = response.json()
    if result.get("format_only") is not True or result.get("ok") is not True:
        raise RelayError("Server format check did not pass; no scored submission requested")
    return {"format_only": True, "ok": True, "sha256": report["sha256"], "board": panel.board}


def require_quota(panel: Panel) -> dict:
    """Refuse unless the documented daily counters (and any final-phase budget) leave room."""
    quota = api_json("/challenge/integration/quota", authenticated=True)
    task = panel.board.split(":")[0]
    daily = quota.get("daily") if isinstance(quota, dict) else None
    entry = daily.get(task) if isinstance(daily, dict) else None
    names = ("used", "limit", "uploads", "upload_limit")
    if not isinstance(entry, dict) or not all(isinstance(entry.get(n), int) for n in names):
        raise RelayError("Quota schema not recognized; scored upload refused")
    if entry["used"] >= entry["limit"] or entry["uploads"] >= entry["upload_limit"]:
        raise RelayError(f"{task} daily scoring/upload quota exhausted; scored upload refused")
    final = quota.get("official_per_board")
    if final is not None:
        # The page documents that this budget exists, not its layout: refuse unless obvious.
        board = final.get(panel.board) if isinstance(final, dict) else None
        if not (
            isinstance(board, dict)
            and isinstance(board.get("used"), int)
            and isinstance(board.get("limit"), int)
        ):
            raise RelayError(
                "Final-phase board budget schema not recognized; scored upload refused"
            )
        if board["used"] >= board["limit"]:
            raise RelayError("Final-phase board budget exhausted; scored upload refused")
    return {"task": task, **{n: entry[n] for n in names}}


def submit_scored(
    path: Path,
    panel: Panel,
    *,
    approved_sha256: str,
    agent_framework: str,
    agent_model: str,
    model: str | None = None,
    architecture: str | None = None,
    confirm_final: bool = False,
) -> dict:
    """Spend one scored attempt on exactly the file bytes the caller approved.

    P3 test uploads need confirm_final=True (the user's explicit confirmation to spend a
    final attempt); without it the server answers 409 P3_FINAL_CONFIRMATION_REQUIRED.
    """
    approved = approved_sha256.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", approved):
        raise RelayError("--approve-sha256 must be the full 64-hex SHA-256 of the prediction")
    if not agent_framework.strip() or not agent_model.strip():
        raise RelayError("Agent Team uploads must declare agent_framework and agent_model")
    report = validate(path, panel)
    if report["synthetic"] or ":mock" in panel.board:
        raise RelayError("Synthetic fixtures may never be uploaded to the competition")
    if report["sha256"] != approved:
        raise RelayError("Prediction SHA-256 differs from the approved digest; nothing uploaded")
    key = api_key()
    require_real_active(report, panel)
    quota = require_quota(panel)
    # Same board + bytes => same key, so a retry replays rather than spending another attempt.
    idempotency = f"vec-{panel.board}-{approved}"
    if not IDEMPOTENCY_KEY.fullmatch(idempotency):
        raise RelayError("Board key cannot form a valid Idempotency-Key")
    fields = {
        **board_fields(panel),
        "format_only": "false",
        "agent_framework": agent_framework,
        "agent_model": agent_model,
    }
    if model:
        fields["model"] = model
    if architecture:
        fields["architecture"] = architecture
    if confirm_final:
        fields["confirm_final"] = "true"
    with path.open("rb") as handle, session() as client:
        # Hash the same open handle that is uploaded so a replaced path cannot slip through.
        digest = hashlib.sha256()
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
        if digest.hexdigest() != approved:
            raise RelayError("Prediction changed after validation; nothing uploaded")
        handle.seek(0)
        multipart = MultipartEncoder(
            fields={**fields, "file": (path.name, handle, "application/octet-stream")}
        )
        with get_response(
            client,
            "POST",
            API + "/challenge/submissions",
            data=multipart,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": multipart.content_type,
                "Idempotency-Key": idempotency,
            },
        ) as response:
            result = response.json()
    if not isinstance(result, dict) or not isinstance(result.get("id"), str | int):
        raise RelayError("Upload response has no submission id; check GET /challenge/submissions")
    kept = {name: result[name] for name in SUBMISSION_FIELDS if name in result}
    return {
        "submission": kept,
        "board": panel.board,
        "approved_sha256": approved,
        "server_sha256_matches": kept.get("sha256") == approved,
        "bundle_key_matches": kept.get("bundle_key") == panel.board,
        "quota_before": quota,
        "idempotency_key": idempotency,
    }


def scan_evidence(path: Path) -> None:
    """check_secrets reads raw bytes; also scan decompressed gzip (trajectory.jsonl.gz)."""
    check_secrets(path, SECRET_FILES)
    with path.open("rb") as handle:
        compressed = handle.read(2) == b"\x1f\x8b"
    if compressed:
        with tempfile.TemporaryDirectory() as directory:
            plain = Path(directory) / f"decompressed-{path.name}"
            with gzip.open(path, "rb") as source, plain.open("xb") as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
            check_secrets(plain, SECRET_FILES)


def upload_evidence(submission_id: str, kind: str, path: Path, *, note: str | None = None) -> dict:
    """Attach one evidence file (POST /challenge/teams/evidence/{id}); no retries."""
    if kind not in EVIDENCE_KINDS:
        raise RelayError(f"Evidence kind must be one of {', '.join(EVIDENCE_KINDS)}")
    if not SUBMISSION_ID.fullmatch(submission_id):
        raise RelayError("Submission id must be the id returned by the scored upload")
    if path.is_symlink() or not path.is_file():
        raise RelayError("Evidence must be a regular file, not a symlink")
    size = path.stat().st_size
    if size == 0:
        raise RelayError("Empty evidence file")
    if size > LIMIT:
        raise RelayError("Evidence file exceeds 200 MB per-file limit; nothing uploaded")
    # Load the key first so check_secrets also scans for this exact key value.
    key = api_key()
    scan_evidence(path)
    endpoint = f"/challenge/teams/evidence/{submission_id}"
    requirements = api_json(endpoint, authenticated=True)
    max_bytes = requirements.get("max_bytes") if isinstance(requirements, dict) else None
    if isinstance(max_bytes, int) and size > max_bytes:
        raise RelayError("Evidence file exceeds the server max_bytes; nothing uploaded")
    digest = sha256(path)
    fields: dict = {"kind": kind}
    if note:
        fields["note"] = note
    with path.open("rb") as handle, session() as client:
        multipart = MultipartEncoder(
            fields={**fields, "file": (path.name, handle, "application/octet-stream")}
        )
        with get_response(
            client,
            "POST",
            API + endpoint,
            data=multipart,
            headers={"Authorization": f"Bearer {key}", "Content-Type": multipart.content_type},
        ) as response:
            result = response.json()
    if not isinstance(result, dict):
        raise RelayError("Evidence response not recognized; check GET evidence before resending")
    return {
        "submission_id": submission_id,
        "kind": kind,
        "file": path.name,
        "bytes": size,
        "sha256": digest,
        "server": {name: result[name] for name in EVIDENCE_FIELDS if name in result},
    }
