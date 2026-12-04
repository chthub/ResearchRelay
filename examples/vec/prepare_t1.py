"""Prepare ordinary T1 task files from an existing local P3 manifest and baseline.

Reads metadata and copies small candidate source, scorer code and task-side notes.
No model, data hashes, scorer execution, input updates or dependency installation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from vec_tools.paths import add_root

from researchrelay.harness.task import RESPONSE_FIELDS

INSTRUCTIONS = """Task 1: forecast single-cell log1p(CP10K) expression. Keep the submitted method
in predict.py, using the existing REQUEST_JSON ABI. A public helper input named
program calls predict.py with the correct phase-specific request; do not modify it.
Development inputs are E8.5 and E9.5; predict E10.5. The host evaluates 10 generation
seeds 101..110 against 10 fixed scorer subsamples 1000..1009 (100 paired rows).
Final generation uses the same submitted source with E8.5/E9.5/E10.5 to predict
E12.5; only r1 is delivered. Use the exact board gene order and cell-count limits.
Use request paths and preserve input preprocessing; do not search for development
truth. External stages after E9.5 through E13.5 inclusive are prohibited; the
provided official E10.5 delivery input is a specific exception. Disclose inherited
and added external sources, actual subsets, preprocessing and known license status.
Consult only relevant task_materials/share sections and the supplied baseline notes.
Historical method descriptions do not imply historical source directories are mounted.
The default baseline is experiment 25 from run 8678271, the officially scored
delivery: development mean 74.71624528244375 across 100 rows (metrics.headline), official
T1:test 68.10 (rank 160 / 202; de_score 67.00, de_direction 73.55, mmd_u 69.20, variogram
61.02). At one day it equals experiment 19 (the 8596578 experiment 30 chain with graph-
smoothed residuals and omitted-gene decoding); at two days it runs the moving core for one
day and keeps most rows as unedited latest-stage cells with stratified type quotas.
Experiment review and final review approved it. The previous baseline (experiment 30 from
run 8596578) scored 74.45986614456889. The complete source includes parallel
execution/cache helpers.
Official test feedback: one T1 submission is left and the board keeps the best, so a
delivery must beat 68.10. See task_materials/notes/T1-official-test-feedback.md and
task_materials/prior-candidates/.
The selected package and host evaluation are authoritative when a package override is used.

The final development-score target is 80 headline points. Maximize performance
within the experiment allowance; a gain of +1 is not a stopping or success target.
The scoring baseline stays fixed. effective_improvement means the 95% seed-level
gain interval is above zero. metrics.score_target_met checks whether the mean headline score
across the 100 paired rows is at least 80. With method review required, the evaluator reports
goal not met (passed=false) for every valid result. Finish review checks the numeric target,
the improvement gate, and the research criteria. meaningful_improvement is a legacy +1
diagnostic, not the current goal.
Read metrics.headline as actual performance; the evaluator's score encodes the
effective gate. Select the best supported accepted result even if 80 is not
reached, and report the unmet goal honestly. Local E10.5 evidence does not measure
E12.5 performance.
"""


def prepare(
    legacy_root: Path,
    output: Path,
    baseline_package: Path | None = None,
    role_instructions_dir: Path | None = None,
) -> Path:
    root = legacy_root.resolve(strict=True)
    manifest = json.loads((root / "outputs/team-inputs/t1-p3-task.json").read_text())
    baseline_path = (
        root
        / (
            baseline_package
            if baseline_package is not None
            else Path("outputs/baselines/t1-persistence-quota-8678271-exp25/baseline-package.json")
        )
    ).resolve(strict=True)
    package = json.loads(baseline_path.read_text())
    source_dir = root / package["source_dir"]
    protocol = Path(manifest["metric_protocol_file"]["path"])
    protocol_data = json.loads(protocol.read_text())
    if package["conditions"]["metric_protocol_ref"] != protocol_data["ref"]:
        raise ValueError("Baseline and task use different metric protocols")
    expected = [
        {
            "replicate_id": f"r{i}",
            "training_seed": 100 + i,
            "generation_seed": 100 + i,
            "scorer_seeds": list(range(1000, 1010)),
        }
        for i in range(1, 11)
    ]
    if package["conditions"]["replications"] != expected:
        raise ValueError("Baseline does not use the locked T1 seeds")
    source = {
        path.relative_to(source_dir): path.read_bytes()
        for path in source_dir.rglob("*")
        if path.is_file() and "__pycache__" not in path.relative_to(source_dir).parts
    }
    hashes = {name.as_posix(): hashlib.sha256(data).hexdigest() for name, data in source.items()}
    if "predict.py" not in hashes or package.get("source_files") != hashes:
        raise ValueError(
            "T1 cached baseline scores require source matching the package's SHA-256 manifest"
        )
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    baseline = output / "baseline"
    baseline.mkdir()
    for relative, data in source.items():
        target = baseline / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    inputs_root = Path(manifest["stage_files"]["E9.5"]["path"]).parents[2]
    # Public task-owned companion notes, keyed to the selected baseline package.
    # Never expose the package's private scoring/host evidence directory.
    if package.get("name"):
        companions = inputs_root / "T1/baseline" / package["name"]
        for filename in ("METHOD.md", "sources.json"):
            if (companions / filename).is_file() and not (baseline / filename).exists():
                shutil.copyfile(companions / filename, baseline / filename)
    examples = Path(__file__).resolve().parent
    # The public generation bridge and scoring sandbox need separate mount roots.
    evaluator = output / "evaluator"
    evaluator.mkdir()
    for filename in ("t1_score.py", "score.py", "t1_program.py"):
        shutil.copyfile(examples / filename, evaluator / filename)
    guidance = role_instructions_dir or examples / "role-instructions"
    public = {
        "panels": str(Path(manifest["panel"]["index"]["path"]).parent),
        "previous": manifest["stage_files"]["E8.5"]["path"],
        "reference": manifest["stage_files"]["E9.5"]["path"],
        "program": str(examples / "t1_program.py"),
        "baseline_source": str(baseline),
        "task_materials": str(inputs_root / "T1"),
        "share": str(inputs_root / "share"),
        "external": str(inputs_root / "T1/external"),
    }
    parameters = {
        "panel_input": "panels",
        "goal_score": 80.0,
        "minimum_gain": 1.0,  # Retained diagnostic; the goal is the absolute score above.
        "reuse_baseline": True,
        "require_method_review": True,
        "replications": [
            {key: rep[key] for key in ("replicate_id", "training_seed", "generation_seed")}
            for rep in expected
        ],
        "generation_config": {
            "schema_version": 1,
            "parameters": {"method": "worker_source_defined"},
        },
        "development": {
            "board": "T1:val",
            "target_stage": "E10.5",
            "inputs": {"E8.5": "previous", "E9.5": "reference"},
            "horizon": {
                "schema_version": 1,
                "reference_stage": "E9.5",
                "target_stage": "E10.5",
                "days": 1,
            },
        },
        "delivery": {
            "board": "T1:test",
            "target_stage": "E12.5",
            "inputs": {"E8.5": "previous", "E9.5": "reference", "E10.5": "E10_5"},
            "horizon": {
                "schema_version": 1,
                "reference_stage": "E10.5",
                "target_stage": "E12.5",
                "days": 2,
            },
        },
    }
    command = ["/opt/venv/bin/python", "-B", "/inputs/data/program"]
    task = {
        "name": "t1_p3",
        "instructions": INSTRUCTIONS,
        "role_instructions": {
            role: (guidance / f"{role}.md").read_text()
            + "\n"
            + (guidance / f"t1-{role}.md").read_text()
            for role in RESPONSE_FIELDS
        },
        "inputs": public,
        "outputs": ["predict.py"],
        "delivery_outputs": ["r1.h5ad"],
        "documentation_files": ["sources.json"],
        "report_metrics": [
            f"component_scores.{name}.candidate.skill"
            for name in ("de_score", "de_direction", "mmd_u", "variogram")
        ],
        "baseline": str(baseline),
        "evaluator": {
            "directory": str(evaluator),
            "command": ["/opt/venv/bin/python", "-B", "/inputs/evaluator/t1_score.py"],
            "generate": command,
            "finalize": command,
            "private_inputs": {
                "truth": manifest["stage_files"]["E10.5"]["path"],
                "baseline": str(baseline_path),
                "protocol": str(protocol),
            },
            "delivery_inputs": {"E10_5": manifest["stage_files"]["E10.5"]["path"]},
            "parameters": parameters,
        },
    }
    task_path = output / "task.json"
    task_path.write_text(json.dumps(task, ensure_ascii=False, indent=2) + "\n")
    return task_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_root(parser, "--legacy-root", "vec-agent")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--baseline-package",
        type=Path,
        help=(
            "Package relative to --legacy-root unless absolute; "
            "default: t1-persistence-quota-8678271-exp25 "
            "(run 8678271, experiment 25)"
        ),
    )
    parser.add_argument(
        "--role-instructions-dir",
        type=Path,
        help="Embed role Markdown from this directory (relative to cwd; default: bundled guidance)",
    )
    args = parser.parse_args()
    print(prepare(args.legacy_root, args.out, args.baseline_package, args.role_instructions_dir))


if __name__ == "__main__":
    main()
