import pytest

from researchrelay.common import RelayError, load_json, write_json
from researchrelay.providers import claude, get
from researchrelay.providers.codex import snapshot
from researchrelay.providers.deepseek import CATALOG as DEEPSEEK_CATALOG
from researchrelay.providers.deepseek import snapshot as snapshot_deepseek
from researchrelay.providers.glm import snapshot as snapshot_glm


def test_snapshot_keeps_model_and_override_not_auth(tmp_path):
    profile = tmp_path / "profile"
    write_json(
        profile / "models-store.json",
        {
            "openai-codex": {
                "models": [
                    {
                        "provider": "openai-codex",
                        "id": "gpt-6.1-sol",
                        "contextWindow": 500000,
                        "baseUrl": "https://chatgpt.com/backend-api",
                        "reasoning": True,
                    },
                    {"id": "other"},
                ]
            }
        },
    )
    write_json(
        profile / "models.json",
        {
            "providers": {
                "openai-codex": {"modelOverrides": {"gpt-6.1-sol": {"contextWindow": 1050000}}}
            }
        },
    )
    # An invalid auth file makes any accidental credential read observable.
    (profile / "auth.json").write_text("THIS MUST NOT BE PARSED")
    result = snapshot(profile, tmp_path / "snapshot.json")
    assert result["model_called"] is False
    assert result["credentials_read"] is False
    model = load_json(tmp_path / "snapshot.json")["providers"]["openai-codex"]["models"][0]
    assert model["contextWindow"] == 1050000
    assert model["id"] == "gpt-6.1-sol"
    assert "provider" not in model


def test_snapshot_rejects_routing_secrets(tmp_path):
    write_json(
        tmp_path / "models-store.json",
        {
            "openai-codex": {
                "models": [{"id": "gpt-6.1-sol", "baseUrl": "https://example.com?secret=private"}]
            }
        },
    )
    with pytest.raises(RelayError, match="URL"):
        snapshot(tmp_path, tmp_path / "out.json")


def test_glm_snapshot_replaces_key_with_env_reference(tmp_path):
    profile = tmp_path / "profile"
    profile.mkdir()
    provider = {
        "baseUrl": "http://127.0.0.1:18080/v1",
        "api": "openai-completions",
        "apiKey": "!cat /private/token",
        "compat": {"supportsStore": False},
        "models": [{"id": "glm-5.3-flash-local", "contextWindow": 1000, "maxTokens": 100}],
    }
    write_json(profile / "models.json", {"providers": {"glm-local": provider}})
    snapshot_glm(profile, tmp_path / "glm.json")
    saved = load_json(tmp_path / "glm.json")["providers"]["glm-local"]
    assert saved["apiKey"] == "$RELAY_GLM_TOKEN"
    assert "/private/token" not in (tmp_path / "glm.json").read_text()
    provider["baseUrl"] = "http://10.0.0.5:18080/v1"
    write_json(profile / "models.json", {"providers": {"glm-local": provider}}, exclusive=False)
    with pytest.raises(RelayError, match="loopback"):
        snapshot_glm(profile, tmp_path / "other.json")


def test_deepseek_snapshot_copies_catalog_entry_with_key_reference(tmp_path, monkeypatch):
    if not DEEPSEEK_CATALOG.is_file():
        pytest.skip("Pi DeepSeek catalog missing")
    # Split so this source (and the harness diff) does not look like a key to check_secrets.
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-" + "must-not-be-copied-0123456789abcdef")
    result = snapshot_deepseek(DEEPSEEK_CATALOG, tmp_path / "ds.json")
    assert result["model_called"] is False and result["credentials_read"] is False
    text = (tmp_path / "ds.json").read_text()
    assert "must-not-be-copied" not in text
    saved = load_json(tmp_path / "ds.json")["providers"]["deepseek"]
    assert saved["apiKey"] == "$RELAY_DEEPSEEK_API_KEY"
    assert saved["baseUrl"] == "https://api.deepseek.com"
    (model,) = saved["models"]
    assert model["id"] == "deepseek-flash" and "provider" not in model
    assert model["contextWindow"] == 1000000 and model["reasoning"] is True


def test_deepseek_snapshot_rejects_other_endpoints(tmp_path):
    entry = {
        "id": "deepseek-flash",
        "api": "openai-completions",
        "baseUrl": "https://proxy.example.com",
        "provider": "deepseek",
        "type": "chat",
    }
    write_json(tmp_path / "cat.json", {"openai-completions": {"chat:deepseek-flash": entry}})
    with pytest.raises(RelayError, match="endpoint"):
        snapshot_deepseek(tmp_path / "cat.json", tmp_path / "out.json")
    with pytest.raises(RelayError, match="missing"):
        snapshot_deepseek(tmp_path / "cat.json", tmp_path / "out.json", "deepseek-other")


@pytest.mark.parametrize(
    "model", [None, "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-1"]
)
def test_anthropic_snapshot_without_credentials(tmp_path, monkeypatch, model):
    if not claude.CATALOG.is_file():
        pytest.skip("Pi Anthropic catalog missing")
    monkeypatch.setenv(claude.KEY_FILE_ENV, str(tmp_path / "missing-key"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-must-not-be-copied")
    output = tmp_path / "claude.json"

    result = get(claude.NAME).snapshot(output, profile_dir=None, model=model, catalog=None)

    expected = model or claude.MODEL
    assert result["model"] == expected
    assert result["model_called"] is False and result["credentials_read"] is False
    assert "synthetic-must-not-be-copied" not in output.read_text()
    descriptor = load_json(claude.CATALOG)[claude.API][f"chat:{expected}"]
    assert descriptor.pop("provider") == claude.NAME
    assert load_json(output)["providers"] == {
        claude.NAME: {
            "baseUrl": claude.URL,
            "api": claude.API,
            "apiKey": "$" + claude.KEY_ENV,
            "models": [descriptor],
        }
    }


def test_anthropic_fable_5_2_snapshot_requires_a_catalog_entry(tmp_path):
    if not claude.CATALOG.is_file():
        pytest.skip("Pi Anthropic catalog missing")
    model_id = "claude-fable-5-2"
    key = f"chat:{model_id}"
    entries = load_json(claude.CATALOG)[claude.API]
    catalog = claude.CATALOG
    output = tmp_path / "fable.json"
    if key not in entries:
        with pytest.raises(RelayError, match=f"{model_id}.*missing"):
            claude.snapshot(catalog, output, model_id)
        # Exercise selection of the new ID without assuming a future vendor descriptor.
        catalog = tmp_path / "synthetic-catalog.json"
        entries[key] = {
            "id": model_id, "type": "chat", "provider": claude.NAME,
            "api": claude.API, "baseUrl": claude.URL,
        }
        write_json(catalog, {claude.API: entries})
    assert claude.snapshot(catalog, output, model_id)["model"] == model_id
    (saved,) = load_json(output)["providers"][claude.NAME]["models"]
    assert saved == {k: v for k, v in entries[key].items() if k != "provider"}


def test_anthropic_snapshot_rejects_other_endpoints(tmp_path):
    catalog = tmp_path / "catalog.json"
    entry = {
        "id": claude.MODEL, "api": claude.API, "baseUrl": "https://proxy.example.com",
        "provider": claude.NAME, "type": "chat",
    }
    write_json(catalog, {claude.API: {f"chat:{claude.MODEL}": entry}})
    with pytest.raises(RelayError, match="endpoint"):
        claude.snapshot(catalog, tmp_path / "out.json")
    with pytest.raises(RelayError, match="missing"):
        claude.snapshot(catalog, tmp_path / "out.json", "not-in-catalog")
