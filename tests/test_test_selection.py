"""Scope guards and default test-layer selection; no subprocess or sandbox launch."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import pytest_configure


def config(root: Path, files=(), *, full=False, expression="", help=False, markers=False):
    values = {"file_or_dir": files, "full_suite": full, "help": help, "markers": markers}
    return SimpleNamespace(
        rootpath=root,
        invocation_params=SimpleNamespace(dir=root),
        getoption=values.__getitem__,
        option=SimpleNamespace(markexpr=expression),
    )


def test_bare_pytest_requires_explicit_full_suite_opt_in(tmp_path):
    with pytest.raises(pytest.UsageError, match="--full-suite"):
        pytest_configure(config(tmp_path))


@pytest.mark.parametrize("selection", ["tests", ".", "tests/missing.py", "outside.py"])
def test_directories_missing_files_and_outside_tests_are_not_targeted(tmp_path, selection):
    (tmp_path / "tests").mkdir()
    (tmp_path / "outside.py").write_text("# outside the test directory\n")
    with pytest.raises(pytest.UsageError, match="explicit files under tests"):
        pytest_configure(config(tmp_path, [selection]))


@pytest.mark.parametrize("suffix", ["", "::test_example", "::test_example[value]"])
def test_file_and_node_id_default_to_unit_layer(tmp_path, suffix):
    path = tmp_path / "tests/test_example.py"
    path.parent.mkdir()
    path.write_text("# test selection fixture\n")
    selected = config(tmp_path, ["tests/test_example.py" + suffix])
    pytest_configure(selected)
    assert selected.option.markexpr == "not integration"


def test_explicit_integration_selection_is_preserved(tmp_path):
    path = tmp_path / "tests/test_example.py"
    path.parent.mkdir()
    path.write_text("# test selection fixture\n")
    selected = config(tmp_path, [str(path)], expression="integration")
    pytest_configure(selected)
    assert selected.option.markexpr == "integration"


def test_full_suite_includes_both_layers_without_scope_requirement(tmp_path):
    selected = config(tmp_path, full=True)
    pytest_configure(selected)
    assert selected.option.markexpr == ""


@pytest.mark.parametrize("flag", ["help", "markers"])
def test_read_only_cli_help_does_not_need_test_selection(tmp_path, flag):
    pytest_configure(config(tmp_path, help=flag == "help", markers=flag == "markers"))
