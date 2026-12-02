"""Only task I/O and evaluator protocol are domain-dependent."""

import hashlib
import importlib
import json
from pathlib import Path

import pytest

from researchrelay.common import RelayError
from researchrelay.harness.task import (
    RESPONSE_FIELDS,
    Evaluation,
    Task,
    parse_experiments,
    read_json,
)

PROJECT = Path(__file__).parents[1]
EXAMPLE = PROJECT / "tests/fixtures/sum/task.json"


def task_file(tmp_path, **changes):
    value = json.loads(EXAMPLE.read_text())
    value["inputs"] = {"numbers": str(EXAMPLE.parent / "numbers.txt")}
    value["evaluator"]["directory"] = str(EXAMPLE.parent / "evaluator")
    value["evaluator"]["private_inputs"] = {
        "expected": str(EXAMPLE.parent / "private/expected.txt")
    }
    value.update(changes)
    path = tmp_path / "task.json"
    path.write_text(json.dumps(value))
    return path


@pytest.mark.parametrize(
    "legacy", [{}, {"execution": "serial"}, {"execution": "parallel"}, {"execution": "unknown"}]
)
def test_experiments_keep_instruction_and_parent(legacy):
    assert parse_experiments(
        {"stop": False, "experiments": [{"instruction": "Sum", "parent": 0, **legacy}]}, remaining=1
    ) == [{"instruction": "Sum", "parent": 0}]


def test_planner_prompt_includes_valid_rolling_wait():
    planner = PROJECT / "config/harness-roles/planner.md"
    response = '{"stop":false,"experiments":[]}'
    assert response in planner.read_text()
    assert parse_experiments(json.loads(response), remaining=0, allow_empty=True) == []
    with pytest.raises(RelayError, match="nonempty"):
        parse_experiments(json.loads(response), remaining=0)


@pytest.mark.parametrize("parent", [None, True, False, -1, "0", 0.0, [], {}, 1, 3, 5])
def test_parent_requires_zero_or_an_existing_submitted_number(parent):
    with pytest.raises(RelayError, match="parent must be an integer"):
        parse_experiments(
            {"stop": False, "experiments": [{"instruction": "Sum", "parent": parent}]},
            submitted={2, 4},
        )


def test_parent_is_required_and_cannot_reference_another_entry_in_the_batch():
    with pytest.raises(RelayError, match="parent must be an integer"):
        parse_experiments({"stop": False, "experiments": [{"instruction": "Sum"}]})
    with pytest.raises(RelayError, match="parent must be an integer"):
        parse_experiments(
            {
                "stop": False,
                "experiments": [
                    {"instruction": "First", "parent": 0},
                    {"instruction": "Second", "parent": 1},
                ],
            }
        )


@pytest.mark.parametrize("parent", [0, 2, 4])
def test_parent_accepts_exact_submitted_numbers(parent):
    item = {"instruction": "Sum", "parent": parent}
    assert parse_experiments({"stop": False, "experiments": [item]}, submitted={2, 4}) == [item]


def test_example_has_only_public_paths_in_agent_context():
    task = Task.load(EXAMPLE)
    assert task.inputs["numbers"].is_file()
    assert task.public_view() == {
        "name": "sum",
        "instructions": task.instructions,
        "inputs": {"numbers": "/inputs/data/numbers"},
        "outputs": ["answer.txt"],
        "delivery_outputs": ["answer.txt"],
    }
    assert "expected" not in json.dumps(task.public_view())


@pytest.mark.parametrize("name", ["_data", "-data", "host"])
def test_public_input_names_must_be_mountable(tmp_path, name):
    with pytest.raises(RelayError, match="Input/material names"):
        Task.load(task_file(tmp_path, inputs={name: str(EXAMPLE.parent / "numbers.txt")}))


@pytest.mark.parametrize("stage", ["command", "generate", "finalize"])
def test_evaluator_argv_requires_absolute_sandbox_executable(tmp_path, stage):
    path = task_file(tmp_path)
    value = read_json(path)
    value["evaluator"][stage] = ["python", "-I"]
    path.write_text(json.dumps(value))
    with pytest.raises(RelayError, match="absolute sandbox command"):
        Task.load(path)


def test_delivery_inputs_require_finalize(tmp_path):
    path = task_file(tmp_path)
    value = read_json(path)
    value["evaluator"].pop("finalize", None)
    value.pop("delivery_outputs", None)
    value["evaluator"]["delivery_inputs"] = {"query": str(EXAMPLE.parent / "numbers.txt")}
    path.write_text(json.dumps(value))
    with pytest.raises(RelayError, match="delivery inputs require a finalize command"):
        Task.load(path)


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/../b", "a//b", "a\\b", ""])
def test_output_names_cannot_escape(tmp_path, name):
    with pytest.raises(RelayError):
        Task.load(task_file(tmp_path, outputs=[name]))


def test_role_instructions_are_optional_and_positional_construction_is_compatible():
    task = Task.load(EXAMPLE)
    assert task.role_instructions == {}
    assert task.public_view("worker")["role_instruction"] == ""
    assert "role_instruction" not in task.public_view()
    old_style = Task(
        task.name, task.instructions, task.inputs, task.outputs, task.evaluator, (), None
    )
    assert old_style.role_instructions == {}


def test_documentation_file_globs_are_optional_and_public(tmp_path):
    assert Task.load(EXAMPLE).documentation_files == ()
    assert "documentation_files" not in Task.load(EXAMPLE).public_view()
    patterns = ["sources.json", "notes/*.json"]
    task = Task.load(task_file(tmp_path, documentation_files=patterns))
    assert task.documentation_files == tuple(patterns)
    assert task.public_view()["documentation_files"] == patterns
    assert task.public_view("worker")["documentation_files"] == patterns


@pytest.mark.parametrize("patterns", [None, "sources.json", [5], ["../sources.json"]])
def test_documentation_files_require_relative_glob_list(tmp_path, patterns):
    with pytest.raises(RelayError):
        Task.load(task_file(tmp_path, documentation_files=patterns))


def test_task_view_only_includes_the_requested_role_guidance(tmp_path):
    guidance = {role: f"Unique task guidance for {role}" for role in RESPONSE_FIELDS}
    task = Task.load(task_file(tmp_path, role_instructions=guidance))
    assert task.role_instructions == guidance
    assert "role_instructions" not in task.public_view()
    assert not any(text in json.dumps(task.public_view()) for text in guidance.values())
    for role, text in guidance.items():
        view = task.public_view(role)
        assert view == task.public_view() | {"role_instruction": text}
        assert not any(
            other in json.dumps(view) for name, other in guidance.items() if name != role
        )
        assert view["instructions"] == task.instructions
    assert task.public_view("unspecified")["role_instruction"] == ""


@pytest.mark.parametrize("guidance", [{}, {"worker": "Implement from the given baseline"}])
def test_role_instruction_gaps_are_empty(tmp_path, guidance):
    task = Task.load(task_file(tmp_path, role_instructions=guidance))
    assert task.public_view("planner")["role_instruction"] == ""


@pytest.mark.parametrize(
    "guidance", [None, [], "worker.md", {"unknown_role": "text"}, {"worker": 5}]
)
def test_role_instructions_use_known_roles_and_text(tmp_path, guidance):
    with pytest.raises(RelayError, match="role_instructions"):
        Task.load(task_file(tmp_path, role_instructions=guidance))


@pytest.mark.parametrize("name", ["prepare_t2", "prepare_t3"])
def test_vec_smoke_preparation_embeds_shared_role_files_only(tmp_path, monkeypatch, name):
    example = PROJECT / "examples/vec"
    monkeypatch.syspath_prepend(str(example))
    prepare = importlib.import_module(name).prepare
    root = tmp_path / "inputs"
    root.mkdir()
    # Preparation reads only metadata; even these placeholder data paths stay unopened.
    path = prepare(root, tmp_path / "prepared")
    value = json.loads(path.read_text())
    guidance = value["role_instructions"]
    assert set(guidance) == set(RESPONSE_FIELDS)
    for role in RESPONSE_FIELDS:
        assert guidance[role] == (example / "role-instructions" / f"{role}.md").read_text()
    assert "two genuinely different methods" not in json.dumps(value)
    assert "meaningful_improvement" not in json.dumps(guidance)
    assert "actual output_directory" in guidance["worker"]
    assert "exact implementation" in guidance["experiment_reviewer"]


def test_unknown_domain_fields_do_not_silently_change_the_workflow(tmp_path):
    with pytest.raises(RelayError, match="Unknown task fields"):
        Task.load(task_file(tmp_path, target_stage="E99"))


def test_delivery_only_input_can_reuse_private_scoring_file(tmp_path):
    path = task_file(tmp_path)
    value = json.loads(path.read_text())
    value["evaluator"]["finalize"] = ["/bin/true"]
    value["evaluator"]["delivery_inputs"] = value["evaluator"]["private_inputs"]
    path.write_text(json.dumps(value))
    task = Task.load(path)
    assert task.evaluator.delivery_inputs == task.evaluator.private_inputs
    assert "expected" not in task.inputs


@pytest.mark.parametrize("name", ["prepare_t1", "prepare_t2"])
def test_prepared_vec_research_tasks_load(tmp_path, monkeypatch, name):
    monkeypatch.syspath_prepend(str(PROJECT / "examples/vec"))
    prepare = importlib.import_module(name).prepare
    root = tmp_path / "legacy"
    source = root / "source/predict.py"
    source.parent.mkdir(parents=True)
    source.write_text("# synthetic baseline")
    if name == "prepare_t1":
        protocol = root / "protocol.json"
        protocol.write_text('{"ref":"fixture"}')
        manifest = root / "outputs/team-inputs/t1-p3-task.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({
            "metric_protocol_file": {"path": str(protocol)},
            "stage_files": {
                "E8.5": {"path": str(root / "task-inputs/T1/data/E8.5.h5ad")},
                "E9.5": {"path": str(root / "task-inputs/T1/data/E9.5.h5ad")},
                "E10.5": {"path": str(root / "task-inputs/T1-val/E10.5.h5ad")},
            },
            "panel": {"index": {"path": str(root / "task-inputs/T1/panel/index.json")}},
        }))
        baseline = root / "baseline-package.json"
        baseline.write_text(json.dumps({
            "source_dir": "source",
            "source_files": {"predict.py": hashlib.sha256(source.read_bytes()).hexdigest()},
            "conditions": {
                "metric_protocol_ref": "fixture",
                "replications": [
                    {"replicate_id": f"r{i}", "training_seed": 100 + i,
                     "generation_seed": 100 + i, "scorer_seeds": list(range(1000, 1010))}
                    for i in range(1, 11)
                ],
            },
        }))
        path = prepare(root, tmp_path / "prepared", baseline)
    else:
        path = prepare(root, tmp_path / "prepared", research=True, baseline_dir=source.parent)
    config = read_json(path)
    # The prepare functions only write paths; supply small stand-ins for the datasets.
    for raw in config["inputs"].values():
        fixture = Path(raw)
        if fixture.exists():
            continue
        assert fixture.is_relative_to(root)
        if fixture.suffix in {".h5ad", ".py"}:
            fixture.parent.mkdir(parents=True, exist_ok=True)
            fixture.touch()
        else:
            fixture.mkdir(parents=True, exist_ok=True)
    for raw in (*config["evaluator"]["private_inputs"].values(),
                *config["evaluator"]["delivery_inputs"].values()):
        fixture = Path(raw)
        if not fixture.exists():
            assert fixture.is_relative_to(root)
            fixture.parent.mkdir(parents=True, exist_ok=True)
            fixture.touch()
    task = Task.load(path)
    if name == "prepare_t1":
        assert (task.evaluator.directory / "t1_score.py").is_file()
        assert not task.inputs["program"].is_relative_to(task.evaluator.directory)
    assert set(task.evaluator.delivery_inputs.values()).intersection(
        task.evaluator.private_inputs.values()
    )


@pytest.mark.parametrize("mount", ["public", "baseline", "delivery"])
@pytest.mark.parametrize("ancestor", [True, False])
def test_mounts_cannot_overlap_evaluator_directory(tmp_path, mount, ancestor):
    evaluator = tmp_path / "tree/scorer"
    descendant = evaluator / "files"
    descendant.mkdir(parents=True)
    overlap = str(evaluator.parent if ancestor else descendant)
    path = task_file(tmp_path)
    value = read_json(path)
    value["evaluator"]["directory"] = str(evaluator)
    if mount == "public":
        value["inputs"] = {"data": overlap}
    elif mount == "baseline":
        value["baseline"] = overlap
    else:
        value["evaluator"].update(finalize=["/bin/true"], delivery_inputs={"data": overlap})
    path.write_text(json.dumps(value))
    with pytest.raises(RelayError, match="evaluator directory"):
        Task.load(path)


def test_host_record_writes_replace_workspace_links(tmp_path):
    from researchrelay.harness.task import write_json, write_text

    unrelated = tmp_path / "unrelated"
    unrelated.write_text("untouched")
    target = tmp_path / "evaluation.json"
    target.symlink_to(unrelated)
    target.with_suffix(".json.tmp").symlink_to(unrelated)
    write_json(target, {"valid": True})
    assert not target.is_symlink() and json.loads(target.read_text()) == {"valid": True}
    target.unlink()
    target.symlink_to(unrelated)
    write_text(target, "changed workspace text")
    assert target.read_text() == "changed workspace text"
    assert unrelated.read_text() == "untouched"


def test_public_directory_cannot_expose_private_truth(tmp_path):
    with pytest.raises(RelayError, match="private"):
        Task.load(task_file(tmp_path, inputs={"all": str(EXAMPLE.parent)}))


@pytest.mark.parametrize("private_is_directory", [False, True])
def test_baseline_cannot_overlap_private_inputs(tmp_path, private_is_directory):
    directory = tmp_path / "bundle"
    baseline = directory / "baseline" if private_is_directory else directory
    baseline.mkdir(parents=True)
    truth = directory if private_is_directory else directory / "expected.txt"
    if not private_is_directory:
        truth.write_text("private truth")
    path = task_file(tmp_path, baseline=str(baseline))
    value = json.loads(path.read_text())
    value["evaluator"]["private_inputs"] = {"expected": str(truth)}
    path.write_text(json.dumps(value))
    with pytest.raises(RelayError, match="Baseline.*private"):
        Task.load(path)


def test_program_contract_only_gives_worker_public_program_io(tmp_path):
    value = json.loads(task_file(tmp_path).read_text())
    value["delivery_outputs"] = ["final.txt"]
    value["evaluator"].update(
        generate=["/opt/venv/bin/python", "/inputs/candidate/predict.py"],
        finalize=["/opt/venv/bin/python", "/inputs/candidate/predict.py"],
        delivery_inputs={"delivery_numbers": str(EXAMPLE.parent / "numbers.txt")},
        parameters={"target": "a new domain", "seed": 7},
    )
    path = tmp_path / "task.json"
    path.write_text(json.dumps(value))
    task = Task.load(path)
    public = task.public_view("worker")
    assert public["execution_contract"] == {
        "request": {
            "candidate": "/inputs/candidate",
            "inputs": {"numbers": "/inputs/data/numbers"},
            "phase": "development or delivery",
            "parameters": {"target": "a new domain", "seed": 7},
        },
        "delivery_inputs": {"delivery_numbers": "/inputs/data/delivery_numbers"},
    }
    assert public["outputs"] == ["answer.txt"]
    assert public["delivery_outputs"] == ["final.txt"]
    assert "private_inputs" not in json.dumps(public)
    assert "expected.txt" not in json.dumps(public)
    assert "/opt/venv/bin/python" not in json.dumps(public)
    for role in (None, "planner", "experiment_reviewer", "finish_reviewer"):
        assert "execution_contract" not in task.public_view(role)
    # Display filtering leaves the host's execution commands untouched.
    assert task.evaluator.generate == tuple(value["evaluator"]["generate"])
    assert task.evaluator.finalize == tuple(value["evaluator"]["finalize"])


@pytest.mark.parametrize("selection", [None, True, -1, "1"])
def test_stopped_planner_requires_explicit_selection(selection):
    with pytest.raises(RelayError, match="select"):
        parse_experiments({"stop": True, "experiments": [], "selection": selection})


def test_planner_explicit_selection_and_new_tasks_are_separate():
    assert parse_experiments({"stop": True, "experiments": [], "selection": 0}) == []
    assert parse_experiments({"stop": True, "experiments": [], "selection": 3}) == []
    with pytest.raises(RelayError, match="only when stop"):
        parse_experiments({"stop": False, "selection": 1, "experiments": []})
    with pytest.raises(RelayError, match="must return an experiments list"):
        parse_experiments({"stop": False, "instruction": "old implicit task"})


def test_separate_delivery_files_need_explicit_generation(tmp_path):
    with pytest.raises(RelayError, match="finalize"):
        Task.load(task_file(tmp_path, delivery_outputs=["final.txt"]))


@pytest.mark.parametrize("score", [None, True, float("nan"), float("inf"), "3", 10**1000])
def test_valid_scores_are_finite_numbers(score):
    with pytest.raises(RelayError):
        Evaluation.parse({"valid": True, "score": score})


def test_evaluator_owns_arbitrary_metrics_and_goal():
    result = Evaluation.parse(
        {
            "valid": True,
            "score": -0.1,
            "passed": False,
            "metrics": {"latency": 3, "accuracy": 0.99, "per_dataset": [1, 2]},
        }
    )
    assert result.score == -0.1
    assert result.metrics["latency"] == 3
    assert not result.passed
    assert Evaluation.parse(result.to_dict()) == result


def test_invalid_candidate_never_passes_or_receives_a_score():
    for value in ({"valid": False, "score": 0}, {"valid": False, "passed": True}):
        with pytest.raises(RelayError):
            Evaluation.parse(value)
    assert not Evaluation.parse({"valid": False, "score": None}).valid


def test_nonfinite_json_is_rejected_at_file_boundary(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"score": NaN}')
    with pytest.raises(RelayError, match="Non-finite"):
        read_json(path)
