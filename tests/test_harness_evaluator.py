"""Small-file real bubblewrap flows; no model or experiment-environment Python."""

from __future__ import annotations

import dataclasses
import json
import shutil
import time
from pathlib import Path

import pytest

from researchrelay import agentbox
from researchrelay.common import RelayError
from researchrelay.harness.evaluator import (
    EvaluatorRunner,
    _DeliveryOutputFailure,
    check_outputs,
    extract_python_traceback,
)
from researchrelay.harness.role_runtime import live_namespace_members
from researchrelay.harness.task import Evaluation, Evaluator, Task

FIXTURES = Path(__file__).parent / "fixtures" / "harness_evaluator"
RUNTIME = Path(__file__).parents[1] / ".venv"
PYTHON = "/opt/venv/bin/python"


@pytest.fixture
def setup(tmp_path: Path):
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    shutil.copyfile(FIXTURES / "program.py", candidate / "program.py")
    (candidate / "value.txt").write_text("3")
    data, truth, extra = (tmp_path / name for name in ("data", "truth", "extra"))
    data.write_text("2")
    truth.write_text("3")
    extra.write_text("7")
    hidden = tmp_path / "another-run"
    hidden.mkdir()
    (hidden / "secret.txt").write_text("not mounted")
    evaluator = Evaluator(
        directory=FIXTURES,
        command=(PYTHON, "-B", "/inputs/evaluator/score.py"),
        private_inputs={"truth": truth},
        generate=(PYTHON, "-B", "/inputs/candidate/program.py", "generate"),
        finalize=(PYTHON, "-B", "/inputs/candidate/program.py", "finalize"),
        delivery_inputs={"extra": extra},
        parameters={"hidden_host": str(hidden)},
    )
    task = Task(
        "fixture",
        "small file fixture",
        {"data": data},
        ("program.py", "value.txt"),
        evaluator,
        ("nested/delivered.txt",),
    )
    return task, candidate, tmp_path / "runner"


def runner(task: Task, root: Path, *, seconds: float = 15) -> EvaluatorRunner:
    return EvaluatorRunner(
        task, root, runtime_env=RUNTIME, cpus=1, deadline=time.monotonic() + seconds
    )


def test_restore_evaluation_registers_valid_revokes_invalid_without_scoring(setup, tmp_path):
    task, candidate, root = setup
    task = dataclasses.replace(
        task,
        delivery_outputs=(),
        evaluator=dataclasses.replace(task.evaluator, generate=None, finalize=None),
    )
    instance = runner(task, root)
    try:
        instance.restore_evaluation(candidate, Evaluation(True, 3.0, passed=False))
        assert instance.deliver(candidate, tmp_path / "delivery") == {}
        assert instance._sequence == 0 and not list(root.iterdir())
        instance.restore_evaluation(candidate, Evaluation(False, None))
        with pytest.raises(RelayError, match="valid evaluation"):
            instance.deliver(candidate, tmp_path / "invalid-delivery")
    finally:
        instance.close()
    with pytest.raises(RelayError, match="closed"):
        instance.restore_evaluation(candidate, Evaluation(True, 3.0))


@pytest.mark.integration
@pytest.mark.parametrize("reuse_private", [False, True])
def test_real_generate_score_deliver_private_isolation(
    setup, tmp_path: Path, monkeypatch, reuse_private
):
    task, candidate, root = setup
    if reuse_private:
        task.evaluator.delivery_inputs["extra"] = task.evaluator.private_inputs["truth"]
    instance = runner(task, root)
    run = instance._run
    generated_inodes = []

    def observe(*args, **kwargs):
        output = run(*args, **kwargs)
        if kwargs.get("phase") == "delivery":
            generated_inodes.append((output / "nested/delivered.txt").stat().st_ino)
        return output

    monkeypatch.setattr(instance, "_run", observe)
    try:
        evaluation = instance.evaluate(candidate)
        assert evaluation == Evaluation(True, 3.0, True, {"observed": 3}, "fixture score")
        destination = tmp_path / "delivery"
        materials = instance.deliver(candidate, destination)
        assert materials == {"generation_request": root / "execution_3/request"}
        request = json.loads((materials["generation_request"] / "request.json").read_text())
        assert request["phase"] == "delivery" and "private_inputs" not in request
        assert (destination / "nested/delivered.txt").read_text() == (
            "5" if reuse_private else "9"
        )
        assert (destination / "nested/delivered.txt").stat().st_ino == generated_inodes[0]
        assert not (root / "execution_3/work/output/nested/delivered.txt").exists()
        assert (candidate / "program.py").is_file()
        assert (candidate / "value.txt").read_text() == "3"
        assert not (destination / "program.py").exists()
        assert instance._sequence == 3
        for handle in instance._registry.handles_snapshot():
            assert handle.receipt is not None
            assert not live_namespace_members(handle.receipt.namespace_inode)
    finally:
        instance.close()
    instance.close()


@pytest.mark.integration
def test_direct_score_and_valid_goal_unmet_delivery(setup, tmp_path: Path):
    task, candidate, root = setup
    task = dataclasses.replace(
        task,
        delivery_outputs=(),
        evaluator=dataclasses.replace(task.evaluator, generate=None, finalize=None),
    )
    task.evaluator.private_inputs["truth"].write_text("99")
    instance = runner(task, root)
    try:
        result = instance.evaluate(candidate)
        assert result.valid and not result.passed
        destination = tmp_path / "delivery"
        destination.mkdir()
        source_inode = (candidate / "value.txt").stat().st_ino
        assert instance.deliver(candidate, destination) == {}
        assert (destination / "value.txt").read_text() == "3"
        assert (candidate / "value.txt").stat().st_ino == source_inode
        assert (destination / "value.txt").stat().st_ino != source_inode
        assert instance._sequence == 1  # No duplicate scoring for delivery.
        with pytest.raises(RelayError, match="empty"):
            instance.deliver(candidate, destination)
        assert (destination / "value.txt").read_text() == "3"
    finally:
        instance.close()


@pytest.mark.integration
def test_generate_failure_is_invalid_and_next_attempt_can_succeed(setup):
    task, candidate, root = setup
    task.evaluator.parameters["failure"] = "generate"
    instance = runner(task, root)
    try:
        result = instance.evaluate(candidate)
        assert not result.valid and result.score is None
        assert "exit=9" in result.feedback
        assert "generate candidate exploded" in result.feedback
        assert instance._sequence == 1
        task.evaluator.parameters.pop("failure")
        assert instance.evaluate(candidate).valid
    finally:
        instance.close()


@pytest.mark.integration
def test_generation_deadline_closes_namespace_and_returns_invalid(setup):
    task, candidate, root = setup
    task.evaluator.parameters["sleep"] = "generate"
    instance = runner(task, root, seconds=0.8)
    try:
        result = instance.evaluate(candidate)
        assert not result.valid and "deadline" in result.feedback
        assert instance._sequence == 1
        handle = instance._registry.handles_snapshot()[0]
        assert handle.receipt is not None
        assert not live_namespace_members(handle.receipt.namespace_inode)
    finally:
        instance.close()


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["score_failure", "bad_json", "symlink_result"])
def test_scoring_failure_raises(setup, failure: str):
    task, candidate, root = setup
    task.evaluator.parameters[failure] = True
    instance = runner(task, root)
    try:
        with pytest.raises(RelayError):
            instance.evaluate(candidate)
        events = (root.parent / "events.jsonl").read_text()
        assert ("scoring_result_invalid" in events) is (failure != "score_failure")
    finally:
        instance.close()


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["failure", "symlink_delivery", "missing_delivery"])
def test_finalize_failure_never_delivers(setup, tmp_path: Path, failure: str):
    task, candidate, root = setup
    task.evaluator.parameters[failure] = "finalize" if failure == "failure" else True
    instance = runner(task, root)
    try:
        assert instance.evaluate(candidate).valid
        error = RelayError if failure == "failure" else _DeliveryOutputFailure
        with pytest.raises(error):
            instance.deliver(candidate, tmp_path / "delivery")
        assert not (tmp_path / "delivery").exists()
    finally:
        instance.close()


@pytest.mark.integration
@pytest.mark.parametrize("bad_entry", ["symlink", "fifo"])
def test_generated_artifacts_must_be_regular_before_scoring(setup, bad_entry):
    task, candidate, root = setup
    task.evaluator.parameters["bad_entry"] = bad_entry
    instance = runner(task, root)
    try:
        evaluation = instance.evaluate(candidate)
        assert not evaluation.valid
        assert "regular file" in evaluation.feedback
        assert instance._sequence == 1  # Only the generation sandbox ran.
    finally:
        instance.close()


@pytest.mark.integration
def test_delivery_inputs_override_development_inputs(setup, tmp_path: Path):
    task, candidate, root = setup
    task.evaluator.delivery_inputs["data"] = task.evaluator.delivery_inputs["extra"]
    instance = runner(task, root)
    try:
        assert instance.evaluate(candidate).valid
        instance.deliver(candidate, tmp_path / "delivery")
        assert (tmp_path / "delivery/nested/delivered.txt").read_text() == "14"
    finally:
        instance.close()


@pytest.mark.integration
def test_no_bwrap_is_infrastructure_error_not_invalid(setup, monkeypatch):
    task, candidate, root = setup
    which = agentbox.shutil.which
    monkeypatch.setattr(
        agentbox.shutil, "which", lambda name: None if name == "bwrap" else which(name)
    )
    instance = runner(task, root)
    try:
        with pytest.raises(RelayError, match="bwrap"):
            instance.evaluate(candidate)
        assert not (candidate / "forbidden.txt").exists()
    finally:
        instance.close()


@pytest.mark.integration
def test_background_children_closed_before_scoring(setup):
    task, candidate, root = setup
    task.evaluator.parameters["background"] = "generate"
    instance = runner(task, root)
    try:
        assert instance.evaluate(candidate).valid
        generation = instance._registry.handles_snapshot()[0]
        assert generation.receipt is not None
        assert not live_namespace_members(generation.receipt.namespace_inode)
    finally:
        instance.close()


@pytest.mark.integration
def test_invalid_latest_evaluation_revokes_delivery(setup, tmp_path: Path):
    task, candidate, root = setup
    instance = runner(task, root)
    try:
        assert instance.evaluate(candidate).valid
        task.evaluator.parameters["valid"] = False
        assert not instance.evaluate(candidate).valid
        with pytest.raises(RelayError, match="valid evaluation"):
            instance.deliver(candidate, tmp_path / "delivery")
    finally:
        instance.close()


@pytest.mark.parametrize("name", ["../secret", "/absolute", "a/../b", "a//b", "a/./b"])
def test_output_paths_reject_traversal(tmp_path: Path, name: str):
    with pytest.raises(RelayError, match="relative"):
        check_outputs(tmp_path, (name,))


@pytest.mark.parametrize("kind", ["symlink", "parent_symlink", "directory", "fifo", "missing"])
def test_output_files_require_regular_nonsymlink_files(tmp_path: Path, kind: str):
    import os

    hidden = tmp_path / "secret"
    hidden.write_text("private")
    root = tmp_path / "candidate"
    root.mkdir()
    name = "output"
    path = root / name
    if kind == "symlink":
        path.symlink_to(hidden)
    elif kind == "parent_symlink":
        path.symlink_to(tmp_path, target_is_directory=True)
        name = "output/secret"
    elif kind == "directory":
        path.mkdir()
    elif kind == "fifo":
        os.mkfifo(path)
    with pytest.raises(RelayError):
        check_outputs(root, (name,))


def test_missing_candidate_is_invalid_without_execution(setup):
    task, candidate, root = setup
    (candidate / "value.txt").unlink()
    instance = runner(task, root)
    try:
        result = instance.evaluate(candidate)
        assert not result.valid and "value.txt" in result.feedback
        assert instance._sequence == 0
    finally:
        instance.close()


@pytest.mark.parametrize("entry", ["symlink", "directory_symlink", "fifo"])
def test_undeclared_nonregular_candidate_entry_is_invalid_before_generation(setup, entry):
    import os

    task, candidate, root = setup
    extra = candidate / "optional"
    if entry == "fifo":
        os.mkfifo(extra)
    else:
        extra.symlink_to("." if entry == "directory_symlink" else "value.txt")
    instance = runner(task, root)
    try:
        result = instance.evaluate(candidate)
        assert not result.valid and extra.name in result.feedback
        assert instance._sequence == 0
    finally:
        instance.close()


def test_delivery_requires_valid_evaluation_and_runner_must_be_open(setup, tmp_path: Path):
    task, candidate, root = setup
    instance = runner(task, root)
    with pytest.raises(RelayError, match="valid evaluation"):
        instance.deliver(candidate, tmp_path / "delivery")
    instance.close()
    with pytest.raises(RelayError, match="closed"):
        instance.evaluate(candidate)
    with pytest.raises(RelayError, match="closed"):
        instance.deliver(candidate, tmp_path / "delivery")


def test_nonempty_root_is_rejected(tmp_path: Path, setup):
    task, _, _ = setup
    with pytest.raises(RelayError, match="empty"):
        runner(task, tmp_path)


@pytest.mark.parametrize("stderr", ["", "PRIVATE statistics", "ValueError: PRIVATE diagnostic"])
def test_traceback_missing_returns_fixed_feedback(stderr):
    assert extract_python_traceback(stderr) == (
        "Candidate execution failed; no Python traceback was available."
    )


def test_traceback_excludes_diagnostics_source_locals_and_exception_notes():
    traceback = (
        "Traceback (most recent call last):\n"
        '  File "/inputs/candidate/program.py", line 12, in predict\n'
        '    raise ValueError("broken")\n'
        "    secret = PRIVATE\n"
        "ValueError: broken\n"
    )
    result = extract_python_traceback(
        "PRIVATE before\n" + traceback + "PRIVATE exception note\nPRIVATE after\n"
    )
    assert result == (
        "Traceback (most recent call last):\n"
        '  File "/inputs/candidate/program.py", line 12, in predict\n'
        "ValueError"
    )
    assert "PRIVATE" not in result


def test_traceback_keeps_last_complete_chain_and_limits_length():
    old = (
        "Traceback (most recent call last):\n"
        '  File "old.py", line 1, in old\n'
        "KeyError: old\n\nDuring handling of the above exception:\n\n"
    )
    frames = "".join(f'  File "program.py", line {i}, in predict\n' for i in range(200))
    stderr = old + "Traceback (most recent call last):\n" + frames + "ValueError: broken\n"
    result = extract_python_traceback(stderr)
    assert len(result) <= 3000
    assert 'line 199, in predict' in result
    assert result.endswith("ValueError")
    assert "old.py" not in result and "KeyError" not in result
    assert len(extract_python_traceback(stderr + "x" * 5000)) <= 3000
