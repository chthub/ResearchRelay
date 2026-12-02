"""Task contracts prepared by the VEC example."""

import hashlib
import importlib
import json
from pathlib import Path

import pytest

from researchrelay.harness.task import RESPONSE_FIELDS, Task, read_json

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/vec"


@pytest.mark.parametrize("name", ["prepare_t2", "prepare_t3"])
def test_vec_smoke_preparation_embeds_shared_role_files_only(tmp_path, name):
    prepare = importlib.import_module(name).prepare
    root = tmp_path / "inputs"
    root.mkdir()
    # Preparation reads only metadata; even these placeholder data paths stay unopened.
    path = prepare(root, tmp_path / "prepared")
    value = json.loads(path.read_text())
    guidance = value["role_instructions"]
    assert set(guidance) == set(RESPONSE_FIELDS)
    for role in RESPONSE_FIELDS:
        assert guidance[role] == (EXAMPLE / "role-instructions" / f"{role}.md").read_text()
    assert "two genuinely different methods" not in json.dumps(value)
    assert "meaningful_improvement" not in json.dumps(guidance)
    assert "actual output_directory" in guidance["worker"]
    assert "exact implementation" in guidance["experiment_reviewer"]


@pytest.mark.parametrize("name", ["prepare_t1", "prepare_t2"])
def test_prepared_vec_research_tasks_load(tmp_path, name):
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
