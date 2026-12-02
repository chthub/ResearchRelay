# Toy task: curve fitting under a sealed evaluator

The smallest complete ResearchRelay task, and the template for writing your own
([writing a task](../../docs/writing-a-task.md)).

The team must improve `predict.py`, a one-dimensional regressor, until its R² on held-out
points reaches 0.95. The data are synthetic: `y = sin(2x) + x/2 + noise`. The fixed
baseline is a straight-line fit, which scores about 0.6.

| Path | Role |
|---|---|
| `task.json` | task contract: inputs, outputs, evaluator, delivery |
| `baseline/predict.py` | fixed starting candidate, mounted at `/materials/baseline` |
| `evaluator/score.py` | locked scorer: reads the generated `predictions.csv`, never imports candidate code |
| `role-instructions/*.md` | task guidance for each of the four roles |
| `prepare.py` | writes a runnable copy with deterministic data for a given `--seed` |

`prepare.py --out DIR` writes the public training and query points, the held-out answers in
`private/` and a separate delivery query set. Only the scoring sandbox ever sees the
answers. No answers exist for the delivery set.

## Run it

Use the [quick start](../../README.md#run-a-task-on-your-machine) to set up your runtime.

```bash
python examples/toy/prepare.py --out /tmp/toy
researchrelay harness check --task /tmp/toy/task.json
researchrelay harness prepare --task /tmp/toy/task.json --runtime outputs/setup/runtime.json
researchrelay harness run --task /tmp/toy/task.json --runtime outputs/setup/runtime.json \
  --out runs/toy-1 --approve
```

`outputs/setup/runtime.json` names your model and resources; see
[`config/harness-runtime.minimal.example.json`](../../config/harness-runtime.minimal.example.json).

## Without a model

`tests/test_toy_example.py` runs the whole loop in real sandboxes with a scripted fake Pi in
about two seconds: planner → worker → generation → scoring → experiment review → planner
stop → delivery → finish review.

```bash
PYTHONPATH=src:tests python -m pytest tests/test_toy_example.py --full-suite
```

The test checks that the run completed and delivered 200 predictions. It also checks that
the accepted experiment beat the baseline, and that shared `/work` files and role
request logs do not mention the private answer path.

## What to look at in a run

- `run-plan.md`: what was approved, including which paths each sandbox sees.
- `work/worker_reviewer1/`: the experiment's `output/`, `evaluation.json` and `review.json`.
- `events.jsonl`: typed lifecycle events with timestamps.
- `delivery/predictions.csv`: the published delivery after finish approval.
- `researchrelay harness audit --run runs/toy-1`: offline report of scores, timings, model
  usage and role boundaries.
