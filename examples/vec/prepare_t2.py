"""Prepare a T2 engineering smoke or three-board research task without matrix reads."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from vec_tools.paths import add_root

from researchrelay.harness.task import RESPONSE_FIELDS

DEFAULT_BASELINE_SOURCE = Path(
    "vec-agent/outputs/baselines/t2-linear-quantile-embryo-8608888-rewritten/source"
)
FIXED_BASELINE = (
    "The fixed baseline in /materials/baseline is experiment 1 from prior run 8608888."
)

INSTRUCTIONS = """\
Implement predict.py REQUEST_JSON OUTPUT_DIRECTORY using the generic harness ABI.
The host runs one development evaluation with two independent cases:
T2:embryo:val_interp (E7.5) and T2:heart:val_extrap (E10.5). Use only
request.inputs and request.parameters; write embryo.h5ad and heart.h5ad with
exact board panel order and valid spatial_3D coordinates. Finalization uses the
unchanged program to write embryo.h5ad for T2:embryo:test_interp (E7.75) and
heart.h5ad for T2:heart:test_extrap (E12.5). Development truth is private to
evaluator; do not search for or infer it. Public training stages and development
references are listed in inputs. fraction=0.1 and scorer seed=1000 are an
abbreviated engineering-flow smoke check, not the full official or prior
evaluation protocol. No numeric target is configured, so the evaluator reports goal not met
(passed=false) for any valid result. Finish review judges goal_met by successful execution,
valid scoring records, and both correctly named, structurally valid delivery files; numerical
improvement is not required.
Report that this is an engineering workflow result, not an official score. Do
not claim test performance without test truth.
"""


RESEARCH_INSTRUCTIONS = """Implement predict.py REQUEST_JSON OUTPUT_DIRECTORY
using the generic harness ABI.
Read /inputs/data/task_materials/README.md and relevant notes, plus /inputs/data/share rules.
/inputs/data/late_galdos provides permitted late-stage external Galdos / Wu E16.5 RNA data.
See its README and the share rules for use and disclosure requirements; when used, record
its source, stage and subset in sources.json.
Development has three cases: T2:embryo:val_interp (E7.5), T2:heart:val_interp (E8.5),
and T2:heart:val_extrap (E10.5). Only public stages in request.inputs are fitting inputs;
validation answers remain host-private for scoring. Do not fit or construct development
predictions from target measurements extracted from validation answers, including summaries
in documentation. Host scores and metric summaries may guide comparison and selection but
must not be inverted to recover target properties. Use each board's panel and cell bounds.
Write embryo.h5ad, heart_interp.h5ad and heart.h5ad with already-log-normalized finite
nonnegative expression and aligned finite cells-by-3 spatial_3D coordinates.
Finalization runs the unchanged predictor with phase=delivery: embryo becomes
T2:embryo:test_interp (E7.75), heart extrapolation becomes T2:heart:test_extrap (E12.5).
Heart interpolation has no test board: skip cases without delivery_board in delivery.
Write only embryo.h5ad and heart.h5ad there. Resolve board and reference from each case and phase,
not by globbing training for the latest stage. Delivery-only validation inputs permit measured
E7.5 before E7.75 and E10.5 before E12.5, under the shared P3 data-use rules.
Do not require those inputs during development or fit against private validation answers.
Final review independently inspects delivered H5AD genes in panel order, board cell bounds,
finite nonnegative expression and finite (n,3) coordinates; completed=true alone does not
validate content. Do not regenerate or score delivery again.

The absolute development target is 80 points, within the experiment allowance.
Maximize supported performance within that allowance; +1 is not a stopping rule.
Research success additionally needs at least two genuinely different implemented methods
that pass result review and evidence for the selected independent contribution.
Valid negative results count toward method coverage; tuning and combinations do not
by themselves add methods. Below 80, deliver the best supported usable result and
report goal_met=false. The evaluator reports goal met (passed=true) when the weighted mean
of the development board scores across the scoring draws reaches 80 points. Finish review
also judges the research criteria.

The fixed baseline in /materials/baseline is experiment 1 from prior run 8608888.
The default package's original development mean is 67.0499614846879 across 30 rows.
It keeps the previous baseline's method and changes only embryo geometry: before
fixed-slot assignment, sliced linear-quantile interpolation of the two registered
endpoint field clouds along three axes and 61 fixed random directions reshapes the
embryo occupancy proposal, restoring its centroid and RMS after each of six sweeps.
The inherited method combines a categorical embryo population bridge and
Morton pivotal visitation with unanchored bounded-affinity embryo placement and
field-only moment transport; anchored soft heart placement,
source-radius conditional contexts, cross-fitted fine identities, factor 4 population
continuation, annotation-family abundance, local atlas directions and fine-identity
abundance use hurdle-consistent expression.
Heart extrapolation then applies pooled late-rank reliability/reflection from Galdos E16.5
via /inputs/data/late_galdos, with bounded mean updates that preserve zero support.
Both heart branches are unchanged from the previous baseline.
This source passed experiment review, was selected for delivery and approved in final review,
and its delivered predictions have been scored on the official test boards.
It is evaluated once per run under the same protocol as all candidates. copy_last scored
50.89 under this protocol and remains a reference. The previous baseline
(experiment 1 from prior run 8570222) scored 66.73215929174407 under the same protocol.
Development uses
fraction=0.1, seeds=1000..1009, split_half=true, half_seed=0 and metric_seed=0:
10 scoring rows per case, 30 rows total, from three predictions, not biological replicates
or independent refits. Workers submit implementation and public-check evidence without development
scores; the host scores after submission. During repair discuss only scores already supplied
and mark the edited candidate's score as pending.
Planner and reviewers compare identical board/seed rows against fixed baseline and exact parent.
Reviewers read /work/baseline-evaluation.json, the supplied evaluation file and the parent's
corresponding pair evaluation.json (baseline file when parent=fixed baseline).
Name the supported component or whole-method
claim; a compound gain alone does not isolate individual components.
metrics.board_summary gives each board's mean score, raw and skill means and weighted
skill contributions; metrics.rows keeps the per-seed values. No T1-only fields are provided.
Planner and reviewers report all three board means and paired gains separately, as well as their
equal-weight overall mean; explain each board's tradeoffs, including regressions hidden by the mean.
Assignments name changed boards and phases. For unchanged development boards, use the same public
request to generate parent and candidate once and save byte-comparison results in
the experiment's checks/ directory; reuse matching parent generation. Delivery checks inspect
branch logic; when delivery differs from development in input scale or code branch, save results
from the same program's complete phase=delivery path on labelled public stand-ins at a scale close
to delivery.
Do not request real delivery-only inputs or claim file identity before final generation.

Treat interpolation and extrapolation separately. Stage coordinates are independent local
frames with no cross-stage cell correspondence; celltype has no official cross-stage mapping.
Alignment, cell-type matching, geometry scale and the time clock each require an explicit
input-supported assumption. Sol's method-level recipe is an optional frozen analogue control;
record unknown implementation choices before scoring, without inheriting its historical score.
Heart interpolation has no delivery board: gains there change development calibration only.
Spend further experiments there cautiously for a stated selection or transfer question.
The extrapolation board has an unpublished cell-count deduction; the local scorer does not
simulate it. Local scores are calibration evidence, not official scores or hidden-test accuracy.
Never use scores or anchors to infer a target's size, composition, response or other properties.

Official test feedback: the fixed baseline's own locked-run delivery was scored on the P3 test
boards. Heart extrapolation scored 37.86 (rank 126 / 133; development 64.17 for the same code) and
embryo interpolation 66.94 (rank 138 / 184; development 70.94); 50 is copy-last on each board. A
later heart delivery (run 8678272) scored 50.19 and the heart board has no submissions left. The
embryo board has one left and keeps its best score, so a new embryo delivery matters only if its
expected test score exceeds 66.94. Development extrapolates one day; the test extrapolates
two days from E10.5 to E12.5. See task_materials notes/T2-official-test-feedback.md; selection
targets the expected test score, not the development score alone.
"""

EMBRYO_RESEARCH_INSTRUCTIONS = """Implement predict.py REQUEST_JSON OUTPUT_DIRECTORY
using the generic harness ABI.
Embryo-only study: this run has one case, embryo interpolation. Heart boards are out of scope
(the heart test board has no submissions left); heart code inherited in the source is not run.
Read /inputs/data/task_materials/README.md and relevant notes, plus /inputs/data/share rules.
Development has one case: T2:embryo:val_interp (E7.5), interpolated between the public case
reference E7.25 and public E8.0. Only public stages in request.inputs are fitting inputs;
validation answers remain host-private for scoring. Do not fit or construct development
predictions from target measurements extracted from validation answers, including summaries
in documentation. Host scores and metric summaries may guide comparison and selection but
must not be inverted to recover target properties. Use the board's panel and cell bounds.
Write embryo.h5ad with already-log-normalized finite nonnegative expression and aligned
finite cells-by-3 spatial_3D coordinates.
Finalization runs the unchanged predictor with phase=delivery for T2:embryo:test_interp
(E7.75), with measured E7.5 as the delivery reference and public E8.0 as the later endpoint
under the shared P3 data-use rules. Write only embryo.h5ad there. Resolve board and reference
from the case and phase, not by globbing training for the latest stage. Do not require the
delivery reference during development or fit against private validation answers.
Final review independently inspects the delivered H5AD genes in panel order, board cell bounds,
finite nonnegative expression and finite (n,3) coordinates; completed=true alone does not
validate content. Do not regenerate or score delivery again.

The absolute development target is 80 points, within the experiment allowance.
Maximize supported performance within that allowance; +1 is not a stopping rule.
Research success additionally needs at least two genuinely different implemented methods
that pass result review and evidence for the selected independent contribution.
Valid negative results count toward method coverage; tuning and combinations do not
by themselves add methods. Below 80, deliver the best supported usable result and
report goal_met=false. The evaluator reports goal met (passed=true) when the mean embryo
interpolation score across the development scoring draws reaches 80 points. Finish review
also judges the research criteria.

The fixed baseline in /materials/baseline is experiment 1 from prior run 8608888, the officially
scored embryo code. Its embryo development mean is 70.94 over 10 rows (fraction=0.1,
seeds=1000..1009, split_half=true, half_seed=0, metric_seed=0), from one prediction, not
biological replicates or independent refits. Its embryo method combines a categorical
population bridge and Morton pivotal visitation with unanchored bounded-affinity placement,
field-only moment transport and sliced linear-quantile interpolation of the registered endpoint
field clouds that reshapes the occupancy proposal. It is evaluated once per run under the same
protocol as all candidates. Workers submit implementation and public-check evidence without
development scores; the host scores after submission. During repair discuss only scores already
supplied and mark the edited candidate's score as pending.
Planner and reviewers compare identical seed rows against fixed baseline and exact parent.
Reviewers read /work/baseline-evaluation.json, the supplied evaluation file and the parent's
corresponding pair evaluation.json (baseline file when parent=fixed baseline).
metrics.board_summary gives the board's mean score, raw and skill means and weighted skill
contributions; metrics.rows keeps the per-seed values. Delivery checks inspect branch logic;
when delivery differs from development in input scale or code branch, save results from the same
program's complete phase=delivery path on labelled public stand-ins at a scale close to delivery.
Do not request real delivery-only inputs or claim file identity before final generation.
Stage coordinates are independent local frames with no cross-stage cell correspondence; celltype
has no official cross-stage mapping. Alignment, cell-type matching, geometry scale and the time
clock each require an explicit input-supported assumption. Local scores are calibration
evidence, not official scores. Never use scores or anchors to infer a target's size, shape,
composition or other properties.

Official test feedback: this baseline's embryo delivery scored 66.94 on T2:embryo:test_interp
(rank 138 / 184; copy-last = 50; top five 59.2-73.6), versus 70.94 on development; the gap is
almost all occupancy_dice (development 57.5, test 5.5). One embryo submission is left and the
board keeps its best, so a delivery matters only if its expected test score exceeds 66.94. See
task_materials notes/T2-official-test-feedback.md (embryo-only section) and prior-candidates/.
"""


def prepare(
    root: Path,
    out: Path,
    role_instructions_dir: Path | None = None,
    *,
    research: bool = False,
    baseline_dir: Path | None = None,
    embryo_only: bool = False,
) -> Path:
    if embryo_only and not research:
        raise ValueError("embryo_only requires research")
    root = root.resolve(strict=True)
    t2 = root / ("task-inputs/T2-research" if research else "task-inputs/T2")
    val = root / "task-inputs/T2-val"
    example = Path(__file__).resolve().parent
    guidance = role_instructions_dir or example / "role-instructions"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "task.json").exists():
        raise FileExistsError(out / "task.json")
    task = {
        "name": "vec_t2_research" if research else "vec_t2_fast_flow",
        "instructions": RESEARCH_INSTRUCTIONS if research else INSTRUCTIONS,
        "role_instructions": {
            role: (guidance / f"{role}.md").read_text()
            + (
                "\n" + (guidance / f"t2-{'embryo-' if embryo_only else ''}{role}.md").read_text()
                if research
                else ""
            )
            for role in RESPONSE_FIELDS
        },
        "inputs": {
            "panels": str(t2 / "panel"),
            "training": str(t2 / "data"),
            "embryo_reference": str(t2 / "data/E8.0.h5ad"),
            "heart_reference": str(t2 / "data/E9.5.h5ad"),
            "embryo_reference_delivery": str(t2 / "data/E8.0.h5ad"),
            "heart_reference_delivery": str(t2 / "data/E9.5.h5ad"),
            "task_materials": str(t2),
            "share": str(root / "task-inputs/share"),
        },
        "outputs": ["predict.py"],
        "delivery_outputs": ["embryo.h5ad", "heart.h5ad"],
        "evaluator": {
            "directory": str(example),
            "command": ["/opt/venv/bin/python", "-B", "/inputs/evaluator/score.py"],
            "private_inputs": {
                "embryo_truth": str(val / "E7.5.h5ad"),
                "heart_truth": str(val / "E10.5.h5ad"),
            },
            "generate": ["/opt/venv/bin/python", "-B", "/inputs/candidate/predict.py"],
            "finalize": ["/opt/venv/bin/python", "-B", "/inputs/candidate/predict.py"],
            "delivery_inputs": {
                "embryo_reference_delivery": str(t2 / "data/E8.0.h5ad"),
                "heart_reference_delivery": str(t2 / "data/E9.5.h5ad"),
            },
            "parameters": {
                "panel_input": "panels",
                "cases": [
                    {
                        "board": "T2:embryo:val_interp",
                        "delivery_board": "T2:embryo:test_interp",
                        "reference": "embryo_reference",
                        "truth": "embryo_truth",
                        "prediction": "embryo.h5ad",
                    },
                    {
                        "board": "T2:heart:val_extrap",
                        "delivery_board": "T2:heart:test_extrap",
                        "reference": "heart_reference",
                        "truth": "heart_truth",
                        "prediction": "heart.h5ad",
                    },
                ],
                "sampling": {
                    "fraction": 0.1,
                    "seeds": [1000],
                    "split_half": True,
                    "half_seed": 0,
                    "metric_seed": 0,
                },
            },
        },
    }
    if research:
        task["documentation_files"] = ["sources.json"]
        inputs = task["inputs"]
        inputs["embryo_reference"] = str(t2 / "data/E7.25.h5ad")
        inputs["heart_interp_reference"] = str(t2 / "data/E8.25_late.h5ad")
        inputs["external"] = str(t2 / "external")
        inputs["late_galdos"] = str(root / "task-inputs/T1/external/galdos_wu_e16_5")
        # Validation answers are absent from public inputs, including delivery aliases.
        del inputs["embryo_reference_delivery"]
        del inputs["heart_reference_delivery"]
        evaluator = task["evaluator"]
        evaluator["private_inputs"]["heart_interp_truth"] = str(val / "E8.5.h5ad")
        evaluator["delivery_inputs"] = {
            "embryo_reference": str(val / "E7.5.h5ad"),
            "heart_reference": str(val / "E10.5.h5ad"),
        }
        parameters = evaluator["parameters"]
        parameters["cases"].insert(
            1,
            {
                "board": "T2:heart:val_interp",
                "reference": "heart_interp_reference",
                "truth": "heart_interp_truth",
                "prediction": "heart_interp.h5ad",
            },
        )
        parameters["sampling"]["seeds"] = list(range(1000, 1010))
        parameters["goal_score"] = 80.0
        baseline = out / "baseline"
        source = baseline_dir if baseline_dir is not None else root / DEFAULT_BASELINE_SOURCE
        shutil.copytree(source.resolve(strict=True), baseline)
        if not (baseline / "predict.py").exists() and (baseline / "t2_copy_last.py").is_file():
            shutil.copyfile(baseline / "t2_copy_last.py", baseline / "predict.py")
        if baseline_dir is not None:
            task["instructions"] = RESEARCH_INSTRUCTIONS.replace(
                FIXED_BASELINE,
                "The fixed baseline in /materials/baseline is the explicitly supplied baseline; "
                "it overrides default experiment 1 from prior run 8608888.",
            )
        task["baseline"] = str(baseline.resolve())
    if embryo_only:
        task["name"] = "vec_t2_embryo_research"
        task["instructions"] = EMBRYO_RESEARCH_INSTRUCTIONS
        if baseline_dir is not None:
            task["instructions"] = EMBRYO_RESEARCH_INSTRUCTIONS.replace(
                "The fixed baseline in /materials/baseline is experiment 1 from prior run 8608888,",
                "The fixed baseline in /materials/baseline is the explicitly supplied baseline,",
            )
        for key in ("heart_reference", "heart_interp_reference", "late_galdos"):
            del task["inputs"][key]
        task["delivery_outputs"] = ["embryo.h5ad"]
        evaluator = task["evaluator"]
        evaluator["private_inputs"] = {"embryo_truth": evaluator["private_inputs"]["embryo_truth"]}
        evaluator["delivery_inputs"] = {
            "embryo_reference": evaluator["delivery_inputs"]["embryo_reference"]
        }
        cases = evaluator["parameters"]["cases"]
        evaluator["parameters"]["cases"] = [
            c for c in cases if c["board"] == "T2:embryo:val_interp"
        ]
    task["report_metrics"] = [
        f"board_summary.{case['board']}.{metric}"
        for case in task["evaluator"]["parameters"]["cases"]
        for metric in ("raw_mean", "skill_mean")
    ]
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
        help="Use three T2 boards, experiment 1 baseline, thirty scoring rows and goal_score=80",
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        help="Research baseline source directory (default: 8608888 experiment 1 package)",
    )
    parser.add_argument(
        "--embryo-only",
        action="store_true",
        help="With --research: only the embryo interpolation case and embryo.h5ad delivery",
    )
    args = parser.parse_args()
    print(
        prepare(
            args.root,
            args.out,
            args.role_instructions_dir,
            research=args.research,
            baseline_dir=args.baseline_dir,
            embryo_only=args.embryo_only,
        )
    )


if __name__ == "__main__":
    main()
