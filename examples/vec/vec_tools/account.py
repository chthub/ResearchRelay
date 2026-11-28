"""Read-only account preflight with a bounded, privacy-preserving report.

Support the observed flat /me schema and the nested fixture schema. Missing or
unfamiliar fields stay unknown; never infer eligibility from HTTP success alone.
"""

from __future__ import annotations

import os

from researchrelay.common import RelayError, utc_now

from . import api


def account_summary(payload) -> dict:
    if not isinstance(payload, dict):
        raise RelayError("Account response is not an object; schema review required")
    team = payload.get("team")
    team_id = payload.get("team_id")
    team_present = (isinstance(team, dict) and bool(team)) or (
        isinstance(team_id, str) and bool(team_id.strip())
    )
    tracks = [payload.get("track")]
    if isinstance(team, dict):
        tracks.append(team.get("track"))
    known = {track for track in tracks if isinstance(track, str) and track in {"agent", "human"}}
    track = next(iter(known)) if len(known) == 1 else None
    # Do not expose names, affiliations, emails, IDs or arbitrary new fields.
    registered = payload.get("registered")
    stale = payload.get("stale_consents")
    current = len(stale) == 0 if isinstance(stale, list) else None
    return {
        "registered": registered if type(registered) is bool else None,
        "team_present": team_present,
        "track": track,
        "track_conflict": len(known) > 1,
        "consents_current": current,
        "stale_consent_count": len(stale) if isinstance(stale, list) else None,
        "schema_complete": type(registered) is bool
        and team_present
        and track is not None
        and current is not None,
    }


def account_check() -> dict:
    result = {
        "checked_utc": utc_now(),
        "key_present": bool(os.environ.get("VE_CHALLENGE_API_KEY")),
        "account": None,
        "manifest_readable": False,
        "released_files": None,
        "quota_readable": False,
        "errors": [],
        "ready_for_data": False,
        "upload_performed": False,
    }
    if not result["key_present"]:
        result["errors"].append({"step": "configuration", "reason": "missing_key"})
        return result
    try:
        result["account"] = account_summary(api.api_json("/challenge/me", authenticated=True))
    except api.ApiError as error:
        result["errors"].append({"step": "account", "http_status": error.status})
    except RelayError:
        result["errors"].append({"step": "account", "reason": "schema_or_transport_error"})
    try:
        entries = api.list_data()
        result["manifest_readable"] = True
        result["released_files"] = len(entries)
    except api.ApiError as error:
        result["errors"].append({"step": "manifest", "http_status": error.status})
    except RelayError:
        result["errors"].append({"step": "manifest", "reason": "schema_or_transport_error"})
    try:
        quota = api.api_json("/challenge/integration/quota", authenticated=True)
        result["quota_readable"] = isinstance(quota, dict)
    except api.ApiError as error:
        result["errors"].append({"step": "quota", "http_status": error.status})
    except RelayError:
        result["errors"].append({"step": "quota", "reason": "schema_or_transport_error"})
    summary = result["account"]
    result["ready_for_data"] = bool(
        summary
        and summary["schema_complete"]
        and summary["registered"] is True
        and summary["track"] == "agent"
        and summary["consents_current"] is True
        and result["manifest_readable"]
    )
    return result
