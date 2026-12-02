import sys

import pytest
from vec_tools import cli


@pytest.mark.parametrize(
    "result",
    [
        {"execution_ok": False},
        {"execution_ok": True, "candidate": False},
        {"ready_for_data": False},
        {"expression": {"finite_nonnegative": False}},
        {"result": {"execution_ok": False}},
    ],
)
def test_failures_are_nonzero(monkeypatch, result):
    monkeypatch.setattr(sys, "argv", ["vec", "quota"])
    monkeypatch.setattr(cli, "dispatch", lambda args: result)
    assert cli.main() == 1


@pytest.mark.parametrize("command", ["prepare", "run"])
def test_retired_commands_are_not_advertised_or_accepted(command):
    choices = cli.parser().format_help().split("{", 1)[1].split("}", 1)[0].split(",")
    assert command not in choices
    with pytest.raises(SystemExit) as error:
        cli.parser().parse_args([command])
    assert error.value.code == 2


def test_inspection_needs_both_panel_arguments(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys, "argv", ["vec", "inspect-data", "--input", str(tmp_path), "--board", "T1:val"]
    )
    assert cli.main() == 2
