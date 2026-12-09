# ResearchRelay

**Long-horizon autonomous research teams under sealed evaluators.**

ResearchRelay runs a team of LLM agents — planner, workers, experiment reviewers and a
finish reviewer — on a research task with a locked evaluator, for 18–36 hours at a time
without a human in the loop. The operator can promote a reviewed result and carry the
run's written findings into the next run. Development scoring happens on the host in a
separate sandbox that keeps held-out answers from research roles. Candidates report
a task-defined score and sub-metrics. Candidates are reviewed when used as parents or
selected for delivery. Studies test hypotheses, diagnose results, or try new methods on a
smaller problem. Each study is reviewed against its evidence and can seed follow-up work.

It was built by one person, on personal LLM subscriptions, for the
[Virtual Embryo Challenge 2026](https://virtualembryo.ai) Agent Team track. All three
challenge tasks were solved end to end by the agents; the human made go/no-go decisions
and did not design the prediction methods.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results/score-progression-dark.png">
  <img alt="Development scores of the adopted baselines and the final T1 delivery, with official hidden-test scores, for the three challenge tasks" src="docs/results/score-progression-light.png">
</picture>

## Results at a glance

| | |
|---|---|
| Challenge total (T1 + T2 + T3) | **180.9** (68.2 + 58.6 + 54.2); 50 per task = copy-the-last-stage baseline |
| Scored experiments | ~1,200 (each implemented by a worker, scored by the sealed evaluator, reviewed) |
| Model calls / tokens | 123,458 calls · 9.6 B tokens (7.7 B cache reads) |
| Longest unattended run | 36 h budget, 40 experiments, 3 parallel workers |
| API-equivalent cost | ~$1,400 at list prices; actually paid as consumer subscriptions |
| Final standing | _to be filled in after the results announcement (2026-12-12)_ |

Development scores rose on every task. The hidden test is a different setting from
development, and how much carried over depended on the board. Each board allowed two test
submissions (first → second); every development score belongs to the same delivery as the
test score in its row:

| Board | Test vs development setting | Development | Hidden test |
|---|---|---:|---:|
| T1 expression forecast | 2-day instead of 1-day horizon | 74.7 → 75.9 | 68.1 → **68.2** |
| T2 embryo interpolation | same kind of interpolation | 70.9 → 73.0 | **66.9** → 66.2 |
| T2 heart extrapolation | 2-day horizon, shifting composition | 64.2 → 64.2 | 37.9 → **50.2** |
| T3 knockout response | unseen gene | 73.5 → 50.9 | 46.5 → **54.2** |

A higher development score did not always mean a higher test score, so check results on
data that resembles your real use before relying on them. The second T2 heart and T3
submissions recovered by making more conservative predictions and ended near the copy
baseline. [docs/results](docs/results/) has every submission, the agents' own estimates and
what these numbers can and cannot show.

### External benchmarks

The same harness, with only the task package changed, was run on two public benchmarks.
Each was also run as a single-agent control: one agent with the workers' model, the same tools,
sealed evaluator and budget, and no planner or reviewers.

[MLE-bench](https://github.com/openai/mle-bench), `uw-madison-gi-tract-image-segmentation`
(medium complexity), 24 h budget, up to 5 single-A100 jobs at a time, one run per arm.
Scores are from the official MLE-bench grader on its held-out test split:

| | Test score | Medal | Wall time used | Scored on development |
|---|---:|---|---:|---:|
| ResearchRelay team | **0.88728** | **gold** (threshold 0.87917) | 23 h 16 min | 60 experiments |
| Single agent | 0.87785 | silver (threshold 0.87139) | 4 h 59 min | 95 score requests |

The two arms reached almost the same development score (0.8869 and 0.8864); the gap
appeared on the test split. The single agent chose to stop with 19 h of budget left. With
one run per arm, read this as one observation, not a measured effect size.

[ALE-Bench](https://github.com/SakanaAI/ALE-Bench), two heuristic-programming problems,
90 min budget, three runs per arm, scored on the private test cases (performance; rank
among the original contest's participants in parentheses):

| Problem | ResearchRelay team | Single agent |
|---|---|---|
| `ahc011` | 3101 (3rd), 3227 (2nd), 2948 (5th) | 3101 (3rd), 3227 (2nd), 3014 (4th) |
| `ahc039` | 3390 (1st) in all three | 3390 (1st) in all three |

On these short tasks a single agent did as well as the team with far fewer model calls
(49 to 206 per run against 767 to 904). The team structure paid off on the long task, not
on the short ones.

## What a run looks like

The read-only dashboard follows a run live or from a snapshot. This is the last T1 run:
40 experiments in 15.5 hours, each scored against the fixed baseline (dashed line), with the
planner, worker and reviewer turns on a shared time axis.

![Dashboard overview of a 40-experiment T1 run](docs/results/dashboard-overview.png)

<details>
<summary>Experiments table: each experiment's method, development score, gain over the
baseline and whether the reviewer found its claimed contribution supported</summary>

![Dashboard experiments table](docs/results/dashboard-experiments.png)

</details>

## Why ResearchRelay

| Design choice | What it buys | Where |
|---|---|---|
| **Sealed evaluator** — development scoring mounts held-out answers in a host-side sandbox | Research roles cannot inspect held-out labels | `src/researchrelay/harness/evaluator.py` |
| **Task-defined score and sub-metrics** — candidate results show task-chosen metrics alongside parent values | The planner can see which part of a result improved or regressed | `task.json`, task evaluators |
| **Independent review where it matters** | Every study is checked against its evidence; every candidate used as a parent or delivered passes review | `src/researchrelay/harness/engine.py`, role instructions |
| **Relay across runs** — the operator can promote a reviewed result to the next baseline and carry over closeout notes | Progress compounds over dozens of runs instead of restarting | baseline packages, task notes |
| **Built to run unattended** — quota-aware account rotation, token refresh, resume from closed checkpoints | 18–36 h runs on consumer subscriptions | `src/researchrelay/harness/agents.py`, `src/researchrelay/providers/` |
| **Task-agnostic core** — a task is inputs + evaluator + role instructions | Same engine ran three different biology tasks; a toy task is included | `examples/toy`, `examples/vec` |
| **Sandboxed and auditable** — bubblewrap isolation, host-only Codex, DeepSeek and Anthropic credentials, logged network traffic, redacted evidence export | Results can be verified by a third party | `src/researchrelay/agentbox.py`, `modelrelay.py`, `netproxy.py`, `evidence.py` |
| **Cost accounting** — tokens and API-equivalent cost per role, experiment and model | You know what each idea cost | `pi-extensions/`, `src/researchrelay/harness/builtin_audit.py` |

## How it compares

ResearchRelay is a harness, not a new search algorithm: the planner model decides what to
try, and the harness decides what counts. The closest published systems, as their own
papers describe them:

| System | What it optimizes | What judges a candidate | Agent structure |
|---|---|---|---|
| [AIDE](https://arxiv.org/abs/2502.13138) (2025) | ML-engineering code (Kaggle, MLE-bench) | a scalar validation metric per solution node | one agent; a fixed policy picks draft, debug or improve in a tree search |
| [The AI Scientist](https://arxiv.org/abs/2408.06292) (2024) | ML research papers, from idea to write-up | an LLM reviewer prompted with conference guidelines | staged pipeline: ideation, coding agent, write-up, LLM reviewer |
| [AlphaEvolve](https://arxiv.org/abs/2506.13131) (2025) | programs for math and computing-systems problems | a user-supplied evaluation function returning scalar metrics | LLM ensemble proposes code diffs; an evolutionary program database selects |
| [Co-Scientist](https://arxiv.org/abs/2502.18864) (2025) | biomedical hypotheses | tournament ranking among generated hypotheses; selected ones tested in the wet lab | multiple agents that generate, critique and refine hypotheses |
| **ResearchRelay** | predictive methods for a task with held-out truth | a locked task-defined scorer, then an independent LLM review | planner, parallel workers, per-experiment reviewer, finish reviewer |

What the combination adds:

- **VEC candidates are compared on paired seeds.** Candidate and fixed baseline are scored on
  identical seeds in a sandbox the agents cannot read; on T1 a gain whose paired
  95% interval includes zero is scored as no gain, and on T2/T3 the reviewers judge the
  paired per-seed rows.
- **A first attempt can teach something before it wins.** Studies answer a question
  without being scored. Candidate reviewers check the source and evidence before a
  candidate is used as a parent or delivered. The finish reviewer checks the delivery.
- **Progress carries across runs.** The planner chooses the delivery from reviewed results or
  the fixed baseline. The operator decides what to promote and adds closeout findings to the next
  run's task notes, so 18–36-hour runs build on each other. (The AI Scientist's growing idea
  archive is the nearest analogue in the papers above.)
- **Development and hidden-test scores are reported side by side** for every official
  submission, including the ones that transferred badly.
- **It runs on consumer subscriptions**, rotating accounts on quota limits. You can resume
  an interrupted run with a current-format checkpoint, including scored candidates
  that are still awaiting review. Ctrl-C,
  SIGTERM, and reaching the time budget can close a run (use `--extra-seconds` to extend
  the budget). A host killed outright by SIGKILL or a node failure leaves no closed
  checkpoint to resume. Resuming an interrupted implementation or delivery repair is
  unsupported.

## Quick start

Requirements: Linux with `bwrap` (bubblewrap), Python 3.12, [uv](https://docs.astral.sh/uv/),
Node 22.19 or later, and `ripgrep`.
The full test suite includes integration tests that require at least 2 schedulable CPUs.

```bash
make setup
npm ci --ignore-scripts
# core tests, including an end-to-end run of the toy task with a scripted fake model
make test-core
# build a runnable copy of the toy task (synthetic data; answers visible only to the evaluator)
.venv/bin/python examples/toy/prepare.py --out /tmp/toy-task
.venv/bin/researchrelay harness --help
```

### Run a task on your machine

No batch scheduler is needed; a run is one foreground process that starts sandboxed roles
and evaluator calls on the CPUs you give it.

```bash
# 1. log in once to a model account through Pi (an OpenAI Codex subscription: run /login)
node_modules/.bin/pi
# 2. after exiting Pi, write the model descriptor and a runtime file
mkdir -p outputs/setup
.venv/bin/researchrelay model-snapshot --provider openai-codex --profile-dir ~/.pi/agent \
  --out outputs/setup/models.json
cp config/harness-runtime.minimal.example.json outputs/setup/runtime.json
# Edit outputs/setup/runtime.json: set snapshot to "models.json", runtime_env to
# "../../.venv", and node_modules to "../../node_modules". Adjust CPUs and budgets.
# 3. check the plan offline (no credentials read, no model called), then run
.venv/bin/researchrelay harness prepare --task /tmp/toy-task/task.json \
  --runtime outputs/setup/runtime.json
.venv/bin/researchrelay harness run --task /tmp/toy-task/task.json \
  --runtime outputs/setup/runtime.json --out runs/toy-1 --approve
# 4. follow it in the dashboard (http://127.0.0.1:8741 by default)
.venv/bin/python -m researchrelay.dashboard --runs-dir runs
```

Use `researchrelay harness run --loop single` with the same arguments when one agent can
own the task from exploration through final selection. It uses the same locked evaluator
and delivers the candidate the agent selects, without planner or reviewer roles.

The dashboard listens on loopback without sign-in. Use an SSH tunnel to view it from
another machine. Other users on the same host can access the dashboard.

To use Claude instead, set the runtime's `provider` to `anthropic` and its `model` to
`claude-haiku-5-5`. Generate the snapshot with
`.venv/bin/researchrelay model-snapshot --provider anthropic --out outputs/setup/models.json`.
To use a different Claude model, pass `--model` (for example, `--model claude-fable-5-2`)
and set the same model in the runtime. Fable 5.2 supports `minimal`, `low`, `medium`,
`high`, `xhigh`, and `max` thinking.
Set `RELAY_CLAUDE_KEY_FILE` to a private file containing your Anthropic API key, or use
`~/.config/anthropic/api-key`. The key stays on the host.

To launch in the background from a sealed package tied to a source commit, freeze it with
the [local template](examples/local/) and write the package under `outputs/launches/`.
Git ignores `outputs/`, so the generated setup and launch files keep the worktree clean.
On a Slurm cluster omit `--template-dir` to use the [bundled Slurm template](examples/slurm/).

### Optional VEC showcase

[`examples/vec`](examples/vec/) contains the archived challenge task templates and tools.
Install its extra with `uv sync --locked --extra scoring` and run `make test-vec` for
its tests (`tests/vec/` and three baseline test files in `tests/`).
With the extra installed, `make test-all` runs both suites.

## Documentation

- [Architecture](docs/architecture.md): the run loop, sealed evaluation, roles, isolation,
  long unattended runs, relay across runs, accounting and audit.
- [Writing a task](docs/writing-a-task.md): plug in your own task and evaluator, or a new
  model provider; worked through on [`examples/toy`](examples/toy/).
- [Results](docs/results/): score progression data and the script that draws the chart.

## Repository layout

| Path | Contents |
|---|---|
| `src/researchrelay/harness` | run engine: roles, scheduling, evaluator, delivery, resume, events |
| `src/researchrelay/providers` | model providers for agent roles: OpenAI Codex subscription, DeepSeek API, Anthropic Claude API and local GLM |
| `src/researchrelay/dashboard` | live run dashboard |
| `examples/toy` | minimal task: write your own task from here |
| `examples/vec` | optional Virtual Embryo Challenge showcase (T1–T3) |
| `examples/local` | launch template for a single machine, no scheduler |
| `src/researchrelay/deploy` | offline launch packaging and bundled Slurm template |
| `examples/slurm` | Slurm deployment guide and optional helper scripts |

## License

Apache-2.0. The bundled [`agent-skills/paper-lookup`](agent-skills/paper-lookup/) skill is adapted from
[K-Dense-AI/scientific-agent-skills](https://github.com/K-Dense-AI/scientific-agent-skills)
and remains under its MIT license ([LICENSE](agent-skills/paper-lookup/LICENSE), Copyright (c) 2025 K-Dense Inc.).
