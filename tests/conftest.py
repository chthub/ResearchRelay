import os

import pytest

from researchrelay.providers import codex


@pytest.fixture
def isolated_secret_scan(tmp_path, monkeypatch):
    """Give credential scanners only test-owned input files and environment variables."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(codex.AUTH_FILE_ENV, str(tmp_path / "pi-auth.json"))
    for name in ("RELAY_DEEPSEEK_KEY_FILE", "RELAY_CLAUDE_KEY_FILE", "RELAY_GLM_TOKEN_FILE"):
        monkeypatch.setenv(name, str(tmp_path / name))
    for name in tuple(os.environ):
        if any(term in name.upper() for term in ("TOKEN", "API_KEY", "SECRET")):
            if name != "RELAY_GLM_TOKEN_FILE":
                monkeypatch.delenv(name, raising=False)


def pytest_addoption(parser):
    parser.addoption(
        "--full-suite",
        action="store_true",
        help="Allow the full suite, including integration; existing opt-in gates remain.",
    )


def pytest_configure(config):
    if config.getoption("help") or config.getoption("markers"):
        return
    if config.getoption("full_suite"):
        return
    selected = config.getoption("file_or_dir")
    if not selected:
        raise pytest.UsageError(
            "Specify test files/node IDs for targeted checks; use --full-suite for a full run."
        )
    test_root = config.rootpath / "tests"
    for node_id in selected:
        path = (config.invocation_params.dir / node_id.split("::", 1)[0]).resolve()
        if not path.is_relative_to(test_root.resolve()) or not path.is_file():
            raise pytest.UsageError(
                "Targeted checks require explicit files under tests/ (optionally ::test_name); "
                "directory-wide runs require --full-suite."
            )
    if not config.option.markexpr:
        config.option.markexpr = "not integration"

