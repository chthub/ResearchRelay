from unittest.mock import MagicMock

import pytest
from vec_tools import api
from vec_tools.account import account_check, account_summary


def test_no_key_no_network(monkeypatch):
    monkeypatch.delenv("VE_CHALLENGE_API_KEY", raising=False)
    network = MagicMock()
    monkeypatch.setattr(api, "api_json", network)
    result = account_check()
    assert result["ready_for_data"] is False
    assert result["key_present"] is False
    network.assert_not_called()


def test_private_fields_are_not_echoed():
    result = account_summary(
        {
            "registered": True,
            "team": {"track": "agent", "name": "private-team"},
            "email": "private@example.com",
            "stale_consents": [],
            "token": "private-token",
        }
    )
    assert result["schema_complete"]
    assert result["track"] == "agent"
    assert "private" not in str(result)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"registered": "yes", "track": "agent", "stale_consents": []},
        {"registered": True, "team": {"track": "agent"}},
        {"registered": True, "track": "human", "team": {"track": "agent"}, "stale_consents": []},
    ],
)
def test_unknown_or_conflicting_schema_does_not_become_ready(payload):
    assert not account_summary(payload)["schema_complete"]


def test_observed_flat_schema_is_supported_without_exposing_identity():
    result = account_summary(
        {
            "registered": True,
            "team_id": "private-id",
            "team_name": "private-team",
            "display_name": "private-person",
            "email": "private@example.com",
            "track": "agent",
            "stale_consents": [],
        }
    )
    assert result["team_present"]
    assert result["schema_complete"]
    assert result["track"] == "agent"
    assert "private" not in str(result)


@pytest.mark.parametrize("team_id", ["", " ", None, False, 123])
def test_invalid_flat_team_id_remains_unknown(team_id):
    result = account_summary(
        {"registered": True, "team_id": team_id, "track": "agent", "stale_consents": []}
    )
    assert not result["team_present"]
    assert not result["schema_complete"]


def test_stale_consent_content_is_not_exposed():
    result = account_summary(
        {
            "registered": True,
            "team": {"track": "agent"},
            "stale_consents": [{"private_details": "redacted"}],
        }
    )
    assert result["consents_current"] is False
    assert result["stale_consent_count"] == 1
    assert "private" not in str(result)


def test_valid_checks_use_get_endpoints_only(monkeypatch):
    monkeypatch.setenv("VE_CHALLENGE_API_KEY", "UNIT_TEST_PLACEHOLDER")
    calls = []

    def fake(path, **kwargs):
        assert kwargs["authenticated"]
        calls.append(path)
        if path.endswith("/me"):
            return {"registered": True, "team": {"track": "agent"}, "stale_consents": []}
        if path.endswith("/manifest"):
            return {"files": [{"key": "released/a.h5ad"}]}
        return {"daily": {}}

    monkeypatch.setattr(api, "api_json", fake)
    result = account_check()
    assert result["ready_for_data"] is True
    assert result["released_files"] == 1
    assert not result["upload_performed"]
    assert set(calls) == {
        "/challenge/me",
        "/challenge/data/manifest",
        "/challenge/integration/quota",
    }


def test_http_failures_are_safe_and_block_readiness(monkeypatch):
    monkeypatch.setenv("VE_CHALLENGE_API_KEY", "UNIT_TEST_PLACEHOLDER")

    def forbidden(*args, **kwargs):
        raise api.ApiError(403)

    monkeypatch.setattr(api, "api_json", forbidden)
    result = account_check()
    assert not result["ready_for_data"]
    assert len(result["errors"]) == 3
    assert all(error["http_status"] == 403 for error in result["errors"])
