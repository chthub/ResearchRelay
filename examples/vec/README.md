# Virtual Embryo Challenge task bundle

This bundle connects the three tasks of the
[Virtual Embryo Challenge 2026](https://virtualembryo.ai) to the generic harness. Everything
VEC-specific is here: scorers, prepare scripts, role guidance, audit plugins, the evidence
packager and the competition API client. The core package `researchrelay` never imports
this directory.

Challenge data are not included. The prepare scripts expect a workspace at `$VEC_ROOT` (or
`--root`) holding the released `task-inputs/` and, for baseline packages, a
`vec-agent/outputs/baselines/` directory.

## The three tasks

| Task | Predict | Development board | Delivery board |
|---|---|---|---|
| T1 | single-cell expression of a later embryonic stage from earlier stages | `T1:val`: 1-day horizon (E8.5, E9.5 → E10.5) | `T1:test`: 2-day horizon, using E10.5 as well |
| T2 | spatial transcriptomes with 3D coordinates: embryo interpolation, heart extrapolation | `T2:embryo:val_interp`, `T2:heart:val_interp`, `T2:heart:val_extrap` | `T2:embryo:test_interp`, `T2:heart:test_extrap` |
| T3 | spatial response of an embryo to a gene knockout | `T3:gata4` (one Gata4 KO embryo) | `T3:bcatenin`: an unseen gene |

Every candidate is one `predict.py REQUEST_JSON OUTPUT_DIRECTORY`. The same program runs in
development (`phase: development`) and once more for delivery (`phase: delivery`), when
`delivery_inputs` replace the references with the later stages. Validation answers are
mounted only into the scoring sandbox, as `evaluator.private_inputs`.

## Scoring

`score.py` reproduces the challenge metrics through the installed `veckit` scorer. It
computes skill per metric against board anchors, weights the metrics per task, and averages
over subsample draws:

| Task | Metric weights |
|---|---|
| T1 | de_score 0.25, de_direction 0.25, mmd_u 0.30, variogram 0.20 |
| T2 | de_score 0.125, de_direction 0.125, mmd_u 0.15, variogram 0.10, d2_shape / occupancy_dice / scale_log_ratio 1/12 each, neighborhood_mmd 0.25 |
| T3 | de_score 0.30, de_direction 0.25, severity_slope 0.25, mmd_u 0.12, variogram 0.08 |

A missing or non-finite metric makes the evaluation invalid; the scorer never silently
drops a metric and reweights the rest.

- **T1** (`t1_score.py`) pairs candidate and baseline over 10 training/generation seeds × 10
  scoring subsamples (100 rows). It averages within generation seed and computes a 95% t
  interval of the gain. `effective_improvement` requires the lower bound above zero;
  candidates below the gate report the baseline's score. `component_scores` breaks the gain
  down per metric. A candidate whose sources are byte-identical to the baseline reuses the
  baseline's stored rows.
- **T2/T3** (`score.py`) score each board on 10 subsample seeds. They report per-board,
  per-seed rows and a `board_summary`, so a gain on one board cannot hide a loss on another.
  Scoring is parallel over `(board, seed)`; `evaluator.parameters.scoring_workers` limits it.

Local scores are development estimates. In the challenge, the best test scores were 4–19
points below development (first attempts up to 27). The gap was largest where the test
setting moved furthest from development; see [results](../../docs/results/).

## Files

| Path | Purpose |
|---|---|
| `t1.task.json`, `t2.task.json`, `t3.task.json` | minimal task templates with `/REPLACE/...` placeholders |
| `prepare_t1.py`, `prepare_t2.py`, `prepare_t3.py` | build a full research task from the workspace: inputs, baseline, guidance, scorer parameters |
| `launch_tools.py` | `freeze --task t1\|t2\|t3`: sealed launch package with the current task defaults; `smoke`: public-only stand-in task |
| `role-instructions/` | shared guidance per role plus `t1-*`, `t2-*`, `t2-embryo-*`, `t3-*` task supplements |
| `score.py`, `t1_score.py`, `t1_program.py` | scorers; T1 bridge to its original predictor interface |
| `t2_copy_last.py`, `t3_identity.py` | reference predictors (copy the last stage; matched wild type) |
| `build_baseline.py` | package a reviewed experiment as the next baseline; check rewritten documentation with an AST comparison |
| `vec_audit.py`, `t1_audit.py`, `t2_audit.py`, `t3_audit.py`, `spatial_audit.py`, `role_evidence.py` | offline audit plugin: paired gains, lineage, delivery checks, whether reviewers ran the candidate |
| `evidence.py` | redacted evidence package for a finished run |
| `dashboard.json` | dashboard profile: goal, metric columns, reference baseline |
| `vec_tools/` | host tools (`PYTHONPATH=examples/vec python -m vec_tools`): competition API client, board file contract, local scoring, data statistics |
| `.env.example` | name of the competition key variable; set its value only in your shell |

## Preparing and launching

Use the [quick start](../../README.md#run-a-task-on-your-machine) to set up your runtime.

```bash
export VEC_ROOT=/path/to/vec-workspace
python examples/vec/prepare_t2.py --out /tmp/t2 --research      # research task, 3 boards
python examples/vec/prepare_t3.py --out /tmp/t3 --research
python examples/vec/prepare_t1.py --out /tmp/t1                  # --legacy-root defaults to $VEC_ROOT/vec-agent
researchrelay harness prepare --task /tmp/t2/task.json --runtime outputs/setup/runtime.json
```

`--role-instructions-dir DIR` swaps in your own guidance, and `--baseline-dir` or
`--baseline-package` picks another baseline. Prepare scripts embed the guidance into
`task.json`; editing the Markdown afterwards affects only tasks prepared later.

For a batch scheduler, freeze a sealed package instead of running directly:

```bash
python examples/vec/launch_tools.py freeze --task t2 --runtime outputs/setup/runtime.json \
  --out outputs/launches/t2-next \
  --account ACCOUNT --partition PARTITION --cpus 24 --mem 64G --time 14:00:00
```

The package is validated offline, then made read-only, and the tool prints the submit
command; it never submits.

## After a run

```bash
researchrelay harness audit --run RUN --plugin examples/vec/vec_audit.py
python examples/vec/evidence.py --run RUN --launch LAUNCH_PACKAGE
```

The audit writes a new report directory next to the run. It never reads private truth,
reruns generation or scoring, or calls a model.

The evidence packager writes `RUN/evidence/` with `trajectory.jsonl.gz`, `prompts.json`,
`harness.zip` and a `manifest.json`. Trajectories are merged per role instance with their
source line numbers. Prompts include the system prompt as actually sent. Home
directories, user and project names, emails, team IDs and known secrets are replaced, and the
finished package is rescanned until no hit remains.

Known secrets come from the environment, provider credential files and these optional files:

| Variable | File |
|---|---|
| `VEC_CHALLENGE_KEY_FILE` | competition API key; defaults to `$VEC_ROOT/api-key` |

Uploading evidence and submitting predictions go through `vec_tools.api`. The key is loaded
into the host process only, and every submission is a separate, deliberate step.
