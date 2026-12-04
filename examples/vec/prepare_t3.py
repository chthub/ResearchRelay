"""Prepare a T3 engineering smoke or a multi-experiment research task."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from vec_tools.paths import add_root

from researchrelay.harness.task import RESPONSE_FIELDS

DEFAULT_BASELINE_SOURCE = Path(
    "vec-agent/outputs/baselines/t3-discrete-wt-budget-censor-8596580-rewritten/source"
)
FIXED_COMPARATOR = (
    "The fixed comparator in /materials/baseline is experiment 31 from prior run 8596580."
)

INSTRUCTIONS = """Implement predict.py REQUEST_JSON OUTPUT_DIRECTORY using the generic harness ABI.
The host evaluates one development case, T3:gata4, with matched wild-type E8.75 reference
and private validation embryo M164-KO2 (replicate 2) truth. Use only request.inputs and
request.parameters; write prediction.h5ad with exact board gene order and valid spatial_3D.
Finalization runs the unchanged predictor on public E8.75 wild-type reference and writes
prediction.h5ad for T3:bcatenin; it receives no private truth. Development fraction=0.1 and
scorer seed=1000 provide a quick engineering smoke, not the full evaluation.

No numeric target is configured, so the evaluator reports goal not met (passed=false) for any
valid result. Engineering success means the worker runs, the evaluator returns a valid score
row, and finalization produces the correctly named, structurally valid delivery file. Report
workflow validation, not scientific improvement or official score; do not claim β-catenin
prediction accuracy without its truth."""


RESEARCH_INSTRUCTIONS = """Implement predict.py REQUEST_JSON OUTPUT_DIRECTORY
using the generic harness ABI.
Read /inputs/data/task_materials/README.md and relevant notes, plus the shared data-use rules.
Development predicts T3:gata4 from permitted public inputs and the matched E8.75 WT reference;
only the host scorer sees Gata4 embryo M164-KO2/replicate 2. No Gata4 truth is a fitting input.
Finalization uses the same predictor, with phase=delivery and case.delivery_board=T3:bcatenin.
Use the requested phase/board to select the perturbation: Gata4 F/F; Gata6 F/+ in development,
and Ctnnb1 F/F in delivery, both Mesp1-Cre conditional deletions. Do not reuse a Gata4-specific
response as the Ctnnb1 prediction. Write prediction.h5ad in exact board gene order with finite,
nonnegative, already-normalized expression and aligned finite cells-by-3 spatial_3D.

The absolute development target is 80 points. Maximize supported performance within the
experiment allowance; a +1 gain is not a stopping rule. Research success additionally needs
at least two genuinely different implemented, result-reviewed predictive methods and evidence
for the selected independent contribution. Valid negative results count toward method coverage;
tuning and combinations do not automatically add methods. Delivery can succeed below target.

The fixed comparator in /materials/baseline is experiment 31 from prior run 8596580.
The default package's original development mean is 73.54826464370555 across 10 rows.
It combines marginal-matched WT activity gating, unique same-annotation donors and
six-group recovery with strength 32 program response, discrete half-strength WT-stage
experts, cell-entropy power, released-KO factors, a 23-gene lambda 1 background budget,
signal censoring (amplitude 0.2, tau 0.5) and sparse observation.
This candidate was accepted, delivered and approved in final review.
It is evaluated once per run under the same protocol as all candidates. Matched-WT identity
scored 50.95 under this protocol and remains a reference. The previous comparator
(experiment 20 from prior run 8536866) scored 72.80246682756807. Development averages
10 scoring draws (1000..1009), each at fraction=0.1, truth half seed=0, metric seed=0.
This is 10 rows for one prediction and one embryo, not T1's 100-row generation protocol.
Compare the exact same draw seeds against both the fixed comparator and the implementation
parent. The evaluator returns score and metrics.rows with raw/skill components; it does not
return T1's effective_improvement, component_scores or seed_comparison fields.
The evaluator reports goal met (passed=true) when the mean Gata4 development score across
the scoring draws reaches 80 points. Finish review also judges method evidence.
No Ctnnb1 truth is available; Gata4 performance does not measure Ctnnb1 accuracy.

Held-out data include Ctnnb1 perturbations/phenocopies at comparable stages and gene-level
responses or gene sets derived from them, including from papers or memory. For Gata4, only
official released files are permitted and these remain host-private in this run. General
pathway membership, lineage knowledge and WT binding/expression may be used with sources.
Never infer target size, response magnitude or other target properties from anchors or scores.
Use permitted proxy KO/control designs with whole-gene isolation; report control identity,
stage, driver, embryo pools and measured-gene masks. Proxies used to choose a method are
validation. Do not pool independent embryos or call sampling seeds biological replicates.

Official test feedback: the fixed baseline's delivery scored 46.49 on T3:bcatenin (rank 230
of 234; copy = 50; top five 76.7-80.1), versus 73.55 on development. Test skills: de_score
45.40, de_direction 55.86, severity_slope 50.00, mmd_u 28.40, variogram 37.40. One T3
submission is left and the board keeps the best, so a delivery helps only if its expected
test score exceeds 46.49. See notes/T3-official-test-feedback.md and prior-candidates/.
"""


def prepare(
    root: Path,
    out: Path,
    role_instructions_dir: Path | None = None,
    *,
    research: bool = False,
    baseline_dir: Path | None = None,
) -> Path:
    root = root.resolve(strict=True)
    t3 = root / "task-inputs/T3"
    validation = root / "task-inputs/T3-val"
    example = Path(__file__).resolve().parent
    guidance = role_instructions_dir or example / "role-instructions"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "task.json").exists():
        raise FileExistsError(out / "task.json")
    task = {
        "name": "vec_t3_research" if research else "vec_t3_fast_flow",
        "instructions": RESEARCH_INSTRUCTIONS if research else INSTRUCTIONS,
        "role_instructions": {
            role: (guidance / f"{role}.md").read_text()
            + ("\n" + (guidance / f"t3-{role}.md").read_text() if research else "")
            for role in RESPONSE_FIELDS
        },
        "inputs": {
            "panels": str(t3 / "panel"),
            "training": str(t3 / "data"),
            "reference": str(t3 / "data/E8.75.h5ad"),
            "task_materials": str(t3),
            "share": str(root / "task-inputs/share"),
        },
        "outputs": ["predict.py"],
        "delivery_outputs": ["prediction.h5ad"],
        "documentation_files": ["sources.json"],
        "report_metrics": ["board_summary.T3:gata4.raw_mean", "board_summary.T3:gata4.skill_mean"],
        "evaluator": {
            "directory": str(example),
            "command": ["/opt/venv/bin/python", "-B", "/inputs/evaluator/score.py"],
            "private_inputs": {"truth": str(validation / "E8.75_gata4_ko_2.h5ad")},
            "generate": ["/opt/venv/bin/python", "-B", "/inputs/candidate/predict.py"],
            "finalize": ["/opt/venv/bin/python", "-B", "/inputs/candidate/predict.py"],
            "delivery_inputs": {"reference": str(t3 / "data/E8.75.h5ad")},
            "parameters": {
                "panel_input": "panels",
                "cases": [
                    {
                        "board": "T3:gata4",
                        "delivery_board": "T3:bcatenin",
                        "reference": "reference",
                        "truth": "truth",
                        "prediction": "prediction.h5ad",
                    }
                ],
                "sampling": {
                    "fraction": 0.1,
                    "seeds": list(range(1000, 1010)) if research else [1000],
                    "split_half": True,
                    "half_seed": 0,
                    "metric_seed": 0,
                },
            },
        },
    }
    if research:
        baseline = out / "baseline"
        source = baseline_dir if baseline_dir is not None else root / DEFAULT_BASELINE_SOURCE
        shutil.copytree(source.resolve(strict=True), baseline)
        if not (baseline / "predict.py").exists() and (baseline / "t3_identity.py").is_file():
            shutil.copyfile(baseline / "t3_identity.py", baseline / "predict.py")
        if baseline_dir is not None:
            task["instructions"] = RESEARCH_INSTRUCTIONS.replace(
                FIXED_COMPARATOR,
                "The fixed comparator in /materials/baseline is the explicitly supplied baseline; "
                "it overrides default experiment 31 from prior run 8596580.",
            )
        task["baseline"] = str(baseline.resolve())
        task["evaluator"]["parameters"]["goal_score"] = 80.0
    path = out / "task.json"
    path.write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    add_root(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--role-instructions-dir",
        type=Path,
        help="Embed role Markdown from this directory (relative to cwd; default: bundled guidance)",
    )
    parser.add_argument(
        "--research",
        action="store_true",
        help="Use T3 research guidance, experiment 31 baseline, ten draws and goal_score=80",
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        help="Research baseline source directory (default: 8596580 experiment 31 package)",
    )
    args = parser.parse_args()
    print(
        prepare(
            args.root,
            args.out,
            args.role_instructions_dir,
            research=args.research,
            baseline_dir=args.baseline_dir,
        )
    )


if __name__ == "__main__":
    main()
