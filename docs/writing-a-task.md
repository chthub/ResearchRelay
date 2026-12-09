# Writing a task

A task is a directory with a `task.json`, the public inputs, a locked evaluator and
optionally a baseline and role guidance. You do not need plugins or adapters, and the core
needs no changes. This guide uses [`examples/toy`](../examples/toy/) as the worked
example: improve a curve-fitting program until its held-out R² reaches 0.95.

```bash
python examples/toy/prepare.py --out /tmp/toy           # writes /tmp/toy/task.json and data
researchrelay harness check --task /tmp/toy/task.json   # validates the task; no model calls
```

## `task.json`

Relative paths resolve against the directory that holds `task.json`. Unknown fields are
rejected (`harness/task.py`, `Task.load`).

| Field | Meaning |
|---|---|
| `name` | letters, digits, `_` or `-` |
| `instructions` | objective, constraints and the candidate program's contract, shown to every role |
| `inputs` | name → file or directory. Public: read-only for every role and every candidate program |
| `outputs` | files a candidate must leave in its output directory, usually the program |
| `delivery_outputs` | files the final generation must produce; requires `evaluator.finalize`. Defaults to `outputs` |
| `documentation_files` | globs for undeclared files under the output directory (e.g. `METHOD.md`) to ignore when deciding whether a repaired candidate changed |
| `baseline` | fixed starting candidate, mounted read-only at `/materials/baseline` and scored once per run; must not overlap private evaluator inputs |
| `report_metrics` | keys from the scorer’s `metrics` object to report to roles; choose at least two sub-metrics |
| `contributions` | optional task-specific assessment of research claims; see below |
| `role_instructions` | role → text, for `planner`, `worker`, `experiment_reviewer`, `finish_reviewer`; each role sees only its own |
| `evaluator.directory` | trusted scoring and assessment code, mounted at `/inputs/evaluator` only for those programs |
| `evaluator.command` | fixed scorer argv |
| `evaluator.private_inputs` | name → file or directory for scoring, e.g. held-out answers |
| `evaluator.generate` | argv that runs the candidate on the public inputs during development |
| `evaluator.finalize` | argv that runs the selected candidate once for delivery |
| `evaluator.delivery_inputs` | name → input used only by `finalize`; a name shared with `inputs` replaces it |
| `evaluator.parameters` | public JSON passed to candidate programs and the scorer; must not hold secrets |

Public input names start with a letter or digit and cannot be `host`. Public inputs and
the baseline cannot overlap private scoring inputs. Public inputs, the baseline and delivery
inputs cannot contain or sit inside the evaluator directory. Delivery inputs require a
`finalize` command and may reuse a private scoring input, as the prepared VEC T1 and
research T2 tasks do. Delivery-only mounts are available to the finalizer, with no mounts
for research roles or development generation.

The toy task ([`examples/toy/task.json`](../examples/toy/task.json)):

```json
{
  "name": "toy_curve_fit",
  "instructions": "Improve predict.py ... write OUTPUT_DIRECTORY/predictions.csv ...",
  "inputs": {"train": "public/train.csv", "query": "public/query.csv"},
  "outputs": ["predict.py"],
  "delivery_outputs": ["predictions.csv"],
  "documentation_files": ["METHOD.md"],
  "baseline": "baseline",
  "report_metrics": ["r2", "rmse"],
  "evaluator": {
    "directory": "evaluator",
    "command": ["/opt/venv/bin/python", "-I", "/inputs/evaluator/score.py"],
    "generate": ["/opt/venv/bin/python", "-I", "/inputs/candidate/predict.py"],
    "finalize": ["/opt/venv/bin/python", "-I", "/inputs/candidate/predict.py"],
    "private_inputs": {"answers": "private/answers.csv"},
    "delivery_inputs": {"query": "delivery/query.csv"},
    "parameters": {"target_r2": 0.95}
  }
}
```

`/opt/venv` inside every sandbox is the runtime's `runtime_env` Python environment, mounted
read-only.

## The program contract

Each argv starts with an absolute executable path inside its sandbox. The harness appends two
arguments to every argv:

| Program | Arguments | Runs with |
|---|---|---|
| `generate`, `finalize` | `/inputs/request/request.json /work/output` | candidate, public inputs (plus `delivery_inputs` for `finalize`) |
| `command` (scorer) | `/inputs/request/request.json /work/result.json` | candidate, public inputs, evaluator directory, generated outputs when present, private inputs |

The scoring request names everything by sandbox path. For the toy task it looks like this:

```json
{
  "candidate": "/inputs/candidate",
  "inputs": {"train": "/inputs/data/train", "query": "/inputs/data/query"},
  "phase": "development",
  "parameters": {"target_r2": 0.95},
  "generated": "/inputs/generated",
  "private_inputs": {"answers": "/inputs/private/answers"}
}
```

`generated` appears only in a scoring request that followed a generation, and
`private_inputs` only in scoring requests. `phase` is `development` or `delivery`. None of
these sandboxes has network access, model credentials or research tools. Only finalization adds
or replaces inputs using `delivery_inputs`. Without `finalize`, the harness copies the selected
candidate's declared outputs into the delivery.

Without `generate`, the scorer reads the worker's files directly. Use `generate` whenever
candidate code has to run, so that code never executes next to the truth. The toy scorer
([`evaluator/score.py`](../examples/toy/evaluator/score.py)) only reads `predictions.csv`.

## The evaluator result

The scorer writes one JSON object:

```json
{"valid": true, "score": 0.97, "passed": true,
 "metrics": {"r2": 0.97, "rmse": 0.19}, "feedback": "held-out R^2 0.9700 (target 0.95)"}
```

- `valid`: the development evaluation succeeded. Delivery is checked separately.
  Return invalid for candidate faults such as malformed output, with `score: null` and
  `passed: false`. A failed development generation or a scorer stopped by the memory guard
  returns an invalid evaluation. An ordinary scorer crash stops the run.
- `score`: a finite number, higher is better, shown to the planner and reviewers.
- `passed`: the evaluator's own verdict that the goal is met; defaults to `false`.
- `metrics`: a JSON object with finite values. Include at least two meaningful sub-metrics
  so the planner can see what changed even when the total score stays the same.
- `feedback`: diagnostic text shown immediately after the verdict; defaults to an empty string.

Task instructions must explain in plain words what the evaluator's `passed` verdict means for
this task: what the goal is and how it is measured. Roles see it as `goal met` or `goal not met`
for valid evaluations.

Use `report_metrics` to select the sub-metrics shown next to the score. Dots address nested
values, for example `by_dataset_mae_pp.dataset_a`. A key naming an object reports its direct
scalar entries. Keep arrays and other detailed diagnostics in the evaluation file. The first
planner message shows the baseline's metrics. Evaluation reports also append the exact parent's
values inline when the parent is a candidate or the baseline, has those metrics, and both the
candidate and parent values are scalars (numbers, booleans, `null`, or single-token strings
without whitespace). Multi-word summary strings are shown as-is without inline parent
comparison, so tasks can format compact one-line summaries when needed.

`harness check` requires at least two reported metrics. If a baseline is configured, it runs
development evaluation in temporary sandboxes and checks that the baseline has the declared
keys and at least two reportable values. Without `--runtime`, it uses the current Python
environment and one CPU. Use `prepare --runtime ...` to inspect the run plan without scoring.

The repair fingerprint always includes declared outputs and symlink target text. For other
files it excludes `*.pyc`, files under `__pycache__/`, and files matching `documentation_files`.
Keep files read by generation or scoring outside these exclusions, or declare them in `outputs`.

The harness does not rank candidates by `score` or stop when `passed` is true. The planner
selects the delivery explicitly, and the finish reviewer decides `goal_met`. The dashboard's
above-baseline count and filters compare candidate scores against the evaluator's baseline score,
even if a display profile shows a raw metric instead.

### Gating improvements

Noisy tasks should decide in the scorer what counts as an improvement, because only the
scorer sees the truth. One pattern, from
[`examples/vec/t1_score.py`](../examples/vec/t1_score.py):

1. Score candidate and baseline on the same paired draws: seeds, subsamples or folds.
2. Report per-pair gains and build the interval over the units you actually replicate. T1 averages
   its 10 fixed scoring subsamples within each generation seed and builds the interval across
   10 seed means, conditional on those draws and the fixed development specimen. Extra subsamples
   of the same specimen do not measure generalization to a new specimen.
3. Set a flag such as `effective_improvement` only when the interval's lower bound is above
   zero. In T1, candidates below the gate report the baseline's score.
4. Say in the role guidance that reviewers and the planner must use that flag.

## Assessing contributions

To collect research claims in addition to the delivery, add a top-level declaration:

```json
"contributions": {
  "command": ["python", "assess.py"],
  "kinds": [
    {
      "name": "line_improvement",
      "description": "Claim a valid score at least 0.01 above the score of this experiment's parent. Name the parent as the comparison experiment."
    }
  ]
}
```

The first planner message shows each unique kind name and its description verbatim. A
stop response adds `contributions` (possibly empty) to the usual `selection`. A claim
has `experiment`, `kind`, `statement`, and optional `versus` (experiment number, or
`0` for the baseline). The claimed experiment must already exist; a scored candidate
goes through ordinary review-on-use. An experiment that is not accepted cannot carry
an accepted claim.

Put `assess.py` under `evaluator.directory`. The host starts the command in the
scoring sandbox, with `/inputs/evaluator` as its working directory. Use an evaluator
executable or an interpreter and a script in that directory. The harness checks the
entry file and locks the command, kind descriptions and evaluator files with the
evaluation contract. The arguments appended to argv are `/inputs/request/request.json`
and `/work/result.json`. The request has the usual scorer paths (no generated output),
with `phase: "contributions"` and these extra fields:

| Field | Contents |
|---|---|
| `claims` | Planner claims in order, indexed from zero |
| `experiments` | All experiment records: `number`, `parent`, `kind`, `status`, `conclusion` (null for candidates), `evaluation` (null when unscored; includes `valid`, `score`, `passed`, full `metrics`, and `feedback`), and `cost` |
| `baseline` | The baseline evaluation, or null |
| `selection` | Final selection number, or 0 for baseline |

Each `cost` includes `gpu_job_count`, `gpu_seconds` (device count times recorded run
duration, excluding queue time; null if unknown), and `worker_wall_seconds` (sum of
recorded worker turns, including repairs). `model_calls` and `model_cost_usd` are included
when measured and attributable; USD is Pi's API-equivalent cost. Assessment first uses the
evidence available at stop.

Write `{"verdicts": [{"index": 0, "verdict": "accepted", "reason": "..."}]}` with exactly
one verdict per request claim. Use `accepted`, `rejected`, or `needs_review` when the
command cannot decide from its inputs. Reasons are shown to research roles; include
no private inputs or truth. Describe the measured fact and its scope (data, metric and
comparator) in the reason for an `accepted` verdict. The planner gets one correction round,
so every rejection reason must say what was missing or failed and what would qualify. Name
any required control or missing field explicitly, and include the measurements if available.
The host records a command acceptance as `checked`
until the finish reviewer confirms the planner's wording stays within the fact.
The finish reviewer decides `needs_review` claims from the run's evidence. Both checks
are independent of the delivery verdict.

The planner may keep, revise or withdraw claims rejected at assessment or for
overbroad wording in one correction round. Edited claims are sent in one new batch,
indexed within that batch, then reviewed if needed. After a successful delivery repair, the
command reassesses only claims referencing the repaired experiment, before the second finish
review. There is no additional planner correction round.
Command errors and invalid output leave affected claims `not_assessed` without changing
the selection. Final `result.json` records the planner's `statement`, `checked` fact,
status and deciding role or command, with separate `feedback` for wording reviews. For command
verdicts, `checked_attempts` maps experiment numbers (including `0` for the baseline) to scoring
execution IDs such as `execution_2` or to worker attempt numbers for evidence without scoring.
Tasks that omit the declaration do not get contribution fields.

For the single-kind declaration above, an example `assess.py` is:

```python
import json
import sys
from pathlib import Path

request_path, result_path = map(Path, sys.argv[1:])
request = json.loads(request_path.read_text())
records = {item["number"]: item for item in request["experiments"]}
records[0] = {"evaluation": request["baseline"]}

verdicts = []
for index, claim in enumerate(request["claims"]):
    experiment = records[claim["experiment"]]
    parent = experiment["parent"]
    current = experiment["evaluation"] or {}
    reference = records.get(parent, {}).get("evaluation") or {}
    if claim.get("versus") != parent:
        verdict, reason = "rejected", f"Set versus to {parent}, the actual parent."
    elif not current.get("valid"):
        verdict, reason = "rejected", "The claimed experiment needs a valid locked score."
    elif not reference.get("valid"):
        verdict, reason = "rejected", f"Parent {parent} needs a valid locked score."
    else:
        gain = current["score"] - reference["score"]
        verdict = "accepted" if gain >= 0.01 else "rejected"
        reason = f"Gain over parent: {gain:.4f}; required gain: 0.01."
    verdicts.append({"index": index, "verdict": verdict, "reason": reason})

result_path.write_text(json.dumps({"verdicts": verdicts}))
```

## Role guidance

The generic role prompts in [`config/harness-roles/`](../config/harness-roles/) define
role boundaries and permissions. The host sends each assignment or update in plain text.
The role's `respond` tool describes and validates the submission fields.

- A **candidate** saves the required outputs in `output/` for the evaluator. The planner
  sees the score before review. The host reviews a scored candidate before using it as a
  parent or delivering it. If the candidate cannot be accepted, dependent work does not
  start and a rejected delivery selection goes back to the planner.
- A **study** answers a question with saved evidence. It uses the same tools, slots, and
  experiment budget. To get a locked comparison, a study saves all declared task outputs in
  `output/`, with matched control predictions in the same format as a controlled candidate
  when the task supports them. It runs through the same evaluator, including configured
  development generation, without a change to the evaluator contract. Without those outputs,
  it skips evaluation. The reviewer checks the evidence and recomputes the key statistic
  when the saved files allow. The planner receives the conclusion and any evaluation.
  An accepted study's `output/` can start a follow-up experiment; studies have no place in
  candidate rankings and cannot be selected for delivery.

Domain knowledge belongs in
`role_instructions`: what good experiments look like, which controls matter, what reviewers
must verify. The toy `prepare.py` reads
[`role-instructions/<role>.md`](../examples/toy/role-instructions/) and embeds them into
`task.json`. Changing the Markdown later does not affect a prepared or running task.

After each run, update this guidance with what the run taught. That is how progress carries
from one run to the next. The planner selects the run's delivery, and the operator decides
which reviewed result to promote to the next baseline.

## Runtime and running

Models and resources live in a separate runtime file, reusable across tasks. Start from the
[minimal runtime](../config/harness-runtime.minimal.example.json) for a checkout with Pi alone.
The [runtime with extensions](../config/harness-runtime.example.json) shows how to enable
codemode, web access, and asynchronous bash. Install the extensions separately and edit
their mount paths, the skill path, model settings, and budgets for your environment.
For Python source checks, install command-line tools such as `ruff` and `basedpyright`
in the task's runtime environment.

| Field | Meaning |
|---|---|
| `provider`, `model`, `thinking` | defaults for all roles; `roles.<role>` can override them. `thinking` must be a nonempty string. |
| `snapshot` | path to a Pi `models.json` descriptor (`researchrelay model-snapshot` writes one). A role can override it with its own `snapshot` path or inline descriptor object. For Codex, a descriptor can use `modelOverrides` with a model bundled in the configured Pi installation. |
| `runtime_env`, `node_modules` | Python environment with executable `bin/python`; Pi installation directory |
| `cpus`, `max_workers` | total CPUs; parallel experiment limit (each gets a disjoint CPU subset) |
| `planner_mode` | `"batch"` (default) asks the planner after the whole batch; `"rolling"` asks after each finished experiment, grouping results that arrive while the planner is busy |
| `seconds`, `candidates`, `model_calls` | wall-clock, experiment and model-call budgets |
| `max_worker_retries` | formal repairs per experiment after the first attempt (default 1) |
| `default_tools` | list of Pi tool names, or a list of incremental `+tool` / `-tool` entries; can be set per role |
| `extensions`, `skills` | per-role extension entries `{ "mount": "HOST_DIR", "load": "RELATIVE_ENTRY" }` and paths to skill directories containing `SKILL.md` |
| `compaction` | per-role Pi compaction settings object |
| `web_search_config` | web-search settings JSON seeded into each role's private Pi profile. The role can read this file; provide only settings intended for that role. |
| `auth_file`, `auth_fallbacks` | account file (can be set per role) and run-wide list of fallback account files, for providers that support accounts |
| `network`, `network_allowlist` | per-role network mode, default `logged_proxy`, and optional host allowlist |
| `memory_guard` | stop the largest process before the job's memory limit (default true) |
| `gpu` | optional worker GPU jobs; omit for a CPU-only run |

Keep CPU, runtime environment, GPU settings and budgets at the top level.

```bash
researchrelay harness prepare --task /tmp/toy/task.json --runtime outputs/setup/runtime.json
researchrelay harness run --task /tmp/toy/task.json --runtime outputs/setup/runtime.json \
  --out runs/toy-1 --approve
researchrelay harness status --run runs/toy-1
researchrelay harness audit --run runs/toy-1
```

`check` and `prepare` read no credentials and call no model. `run` refuses to start without
`--approve` and always needs a new output directory. `researchrelay harness freeze` builds a
sealed launch package from a git commit and includes a copy of the scorer. External data
paths can still refer to live files: keep them fixed for the run. The default Slurm template
and the bundled role prompts and Pi extensions are available from a checkout or the installed
wheel. Install the Pi Node dependencies separately. The default template generates a script for a
Slurm cluster. Use
`--template-dir` with [`examples/local/`](../examples/local/) to launch on the current machine.
During freeze, `--set 'roles.worker.snapshot="worker.json"'` overrides a template's default
worker model descriptor. `--set roles.worker.contextWindow=VALUE` changes the context window
in the frozen descriptor; direct runs take it from the descriptor itself.

Optional offline analysis can supply an `audit(run_dir, out_dir[, options])` plugin to
`harness audit --plugin PATH`. It returns a dictionary and can write reports under `out_dir`.
An optional `private_paths(run_dir, options)` hook returns path names for the generic
mount audit; it does not need to open private files. No plugin is required for execution.

To see the whole loop without a model, run the toy end-to-end test. A scripted fake Pi plays
every role in real sandboxes:

```bash
PYTHONPATH=src:tests python -m pytest tests/test_toy_example.py --full-suite
```

When an experiment starts, the worker's opening message reports the CPU count
assigned to that experiment and the configured parallel worker limit. Concurrent
experiments get disjoint CPU subsets. All roles and evaluations in the run share
memory. The message reports the smallest readable cgroup memory limit, or the host's
physical memory if there is no readable cgroup limit. When GPU jobs are configured, it
also says whether they use separately allocated CPUs and memory (`slurm`) or share the
run's (`local`).

### Worker GPU jobs

Add a top-level `gpu` section to give workers access to NVIDIA GPUs. The worker can
start a script with `run_gpu` and stop its own jobs with `gpu_cancel`. A notice arrives
when a job finishes. Use `gpu_status` for an immediate snapshot of the queue or a running job. The ordinary worker shell and the evaluator remain CPU-only.
Write task-specific training instructions in the task; use the task's normal outputs
to deliver predictions or trained artifacts.

```json
{
  "gpu": {
    "backend": "slurm",
    "max_gpus_per_job": 1,
    "max_minutes_per_job": 30,
    "max_running_jobs_per_experiment": 1,
    "max_jobs_per_experiment": 8,
    "max_gpu_hours": 40,
    "slurm": {
      "account": "ACCOUNT",
      "partition": "PARTITION",
      "gpu_type": "a100",
      "cpus_per_gpu": 32,
      "memory_per_gpu": "80G"
    }
  }
}
```

- **Required for either backend:** `max_gpus_per_job` and `max_minutes_per_job`
  cap the GPU count and runtime of each job.
- **Optional:** Omit any of these keys to leave that cap unset.
  - `max_running_jobs_per_experiment` limits unfinished jobs (queued, running or
    awaiting confirmation of submission).
  - `max_jobs_per_experiment` limits admitted jobs, including failed and cancelled
    jobs, across all repairs. Both per-experiment caps carry across resume.
  - `max_gpu_hours` caps GPU time across the run. An unfinished job reserves its GPU
    count × requested time. At completion, the harness charges its observed execution
    time and releases the unused reservation. Queue time counts only against the run
    wall clock. If a job is lost or its execution time cannot be checked, its
    reservation is retained. Only jobs known never to have started are charged zero
    when no start time is available.
- The backend's `cpus_per_gpu` and `memory_per_gpu` set defaults and ceilings. A worker
  may request fewer CPUs or less RAM. Memory accepts an integer in MiB or a string
  with an `M`, `G` or `T` suffix.
- With `slurm`, use shared storage for the run, public inputs, harness installation and
  `runtime_env`. Set the account, partition and GPU type in the runtime file. Review
  these settings and the GPU limits in `prepare` before approving the run. Neither
  `check` nor `prepare` contacts the scheduler. If the submission reply is lost,
  the harness looks up the original job by name. While it reports `unknown`, the job
  keeps its reservation and the experiment cannot submit another GPU job until it is resolved.
- For one machine with GPUs, set `"backend": "local"` and use
  `"local": {"cpus_per_gpu": 4, "memory_per_gpu": "16G"}` in place of `slurm`.
  The local queue assigns GPUs within one run and respects an existing
  `CUDA_VISIBLE_DEVICES` selection (use UUIDs or indices from the visible `nvidia-smi`
  inventory). Reserve separate GPUs for other runs or processes. The local backend
  bounds CPU affinity and validates RAM requests; any enforced RAM limit is the machine
  or allocation's limit.
  To reattach to a local process after a resume, continue on the original machine.
- Install a CUDA-enabled library such as PyTorch in `runtime_env`. The GPU node needs
  `nvidia-smi`, bubblewrap, and an NVIDIA driver that exposes GPU UUIDs and device minors
  in `/proc/driver/nvidia/gpus/*/information`. Driver libraries under `/usr` are visible.
  If the driver needs another library directory, set `gpu.driver_library_dir` to that
  directory to mount it read-only and put it on the job's library search path.

Scripts read the same public paths and run in the worker's writable experiment directory.
The job reads the live experiment workspace throughout execution. `gpu-jobs/<job-id>/`
contains logs and a record of the command, resources, timings, state, and exit code.
The harness fingerprints submitted outputs at scoring. When a worker
submits its result or the run shuts down, the host requests cancellation of unfinished
jobs and waits for a terminal status. Scoring can proceed only after confirmation;
if the backend does not confirm shutdown, the run reports GPU shutdown pending.

## Adding a model provider

Providers are plugins in [`src/researchrelay/providers/`](../src/researchrelay/providers/).
The core looks a provider up by the runtime's `provider` name and uses only the `Provider`
interface (`providers/base.py`):

| Member | Purpose |
|---|---|
| `name` | provider registry key |
| `accounts` | `auth_file` / `auth_fallbacks` name switchable billing accounts |
| `validate_role(role, config)` | offline validation of the effective role configuration |
| `secret_files()` | host credential files that evidence scans must search for |
| `acquire(stack, run, private, config, resources, on_refresh)` | fill `ProviderResources` for one role instance, registering every cleanup on `stack` first |
| `snapshot(out, profile_dir=, model=, catalog=)` | write a Pi `models.json` holding one model, without copying credentials |

`ProviderResources` holds a role instance’s proxy or model socket and optional
`refresh` (reloadable authentication), `quota` (parse
a usage-limit error into a reset time), `auth_file` and `covers` (whether an account can
serve until a deadline). The core handles account switching and waiting generically through
these hooks.

The `model-snapshot` receipt reports `credentials_copied: false` for the descriptor and
`model_called: false`. Codex, DeepSeek and GLM may read known host credentials to scan
the written descriptor for leaks.

The built-in providers show the range:

- [`glm.py`](../src/researchrelay/providers/glm.py): a local OpenAI-compatible gateway on
  `http://127.0.0.1:18080`. Set `RELAY_GLM_TOKEN_FILE` to the private file holding the gateway
  token, or use `~/.config/glm/gateway-token`. The host relay inserts the token; Pi gets a
  placeholder key.
- [`codex.py`](../src/researchrelay/providers/codex.py): subscription accounts through Pi OAuth.
  It supports account switching on usage-limit errors. The host refreshes OAuth tokens and
  the model relay inserts the current access token for each request. Override the default login
  path (`~/.pi/agent/auth.json`) with `RELAY_CODEX_AUTH_FILE` or set `auth_file` in the runtime.
  On a request authentication failure, the host can wait up to 60 seconds before rereading the login.
  Pi's OAuth resolver refreshes the configured account file without running inference.
- [`deepseek.py`](../src/researchrelay/providers/deepseek.py): a public API reached through the
  same host-side relay. Set `RELAY_DEEPSEEK_KEY_FILE` to the private file holding the API key.
  Role sandboxes get a placeholder key.
- [`claude.py`](../src/researchrelay/providers/claude.py): Anthropic's Messages API. Use
  `provider: "anthropic"` and generate the snapshot with
  `researchrelay model-snapshot --provider anthropic --out outputs/setup/models.json`.
  The default is `claude-haiku-5-5`; use `--model` with any Anthropic chat model ID in your
  installed Pi catalog. To use Claude only for the planner, set `roles.planner.provider`,
  `roles.planner.model`, `roles.planner.snapshot` and `roles.planner.thinking`; the other roles
  can inherit the runtime defaults.
  Put the API key on one line in a host-only file. Use `chmod 600` to keep the file private.
  Set `RELAY_CLAUDE_KEY_FILE` to that path, or use `~/.config/anthropic/api-key`.
  The relay supplies `x-api-key` on the
  host; the role sees a placeholder. `harness prepare` and `harness check --runtime` report
  thinking levels unsupported by the role's Claude snapshot (for example, `minimal` on
  Haiku 5.5 or `off` on Opus 5.5).

  For a local spend cap, set `RELAY_CLAUDE_SPEND_LIMIT_USD` to a positive amount
  (for example, `100`). Leave it unset for no cap and no ledger. The provider records
  the cost Pi reports for each call in the host-only `RELAY_CLAUDE_SPEND_FILE`
  (default: `<key file>.spend.jsonl`). Use the same ledger and cap across runs that
  share the key. Print the recorded USD total
  with the same environment settings:

  ```bash
  .venv/bin/python -m researchrelay.providers.claude_spend
  ```

  Once the recorded total reaches the limit, the relay refuses new requests. Calls admitted
  before the host records the completions can take the total over the limit. Calls with no
  cost reported to the host, such as when Pi disconnects before reporting a cost, do not
  count. The cap tracks roles configured to use this ledger.

Register a new provider by adding it to `_register_builtins` in `providers/__init__.py`, or
by calling `providers.register(MyProvider())` before the CLI runs. Set the Pi `api` in the
provider or model descriptor. The accounting extension uses that API's bundled Pi
`streamSimple` implementation. A new API protocol needs a corresponding Pi implementation.
