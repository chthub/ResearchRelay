# Architecture

A ResearchRelay **run** gives one agent or a team of LLM roles one task with a locked
evaluator, under fixed time, experiment and model-call budgets. The core knows nothing about
the domain. A task supplies inputs, required outputs, an evaluator and optional role guidance
([writing a task](writing-a-task.md)). A reusable runtime file supplies models, accounts,
CPUs and budgets.

This page describes the mechanisms and where each one lives in `src/researchrelay/`.

The [VEC showcase](../examples/vec/) supplies its own task and tools. Core installation and
`make test-core` do not use it. Install the showcase with `uv sync --locked --extra scoring`
and use `make test-vec` to run `tests/vec/` and the three baseline test files in `tests/`.

## Offline pre-run checks

- `researchrelay harness check` validates the task and its reported metrics. If there is a
  baseline, it runs the baseline in the usual evaluator sandboxes and checks that the
  evaluation provides the declared metrics. It validates any contribution declaration and its
  command file without running that command. With `--runtime`, it also validates runtime
  and provider settings and uses the configured Python environment for evaluation.
- `researchrelay harness prepare` requires a runtime file, validates the task and runtime
  configuration without running the evaluator, and prints a run plan: models and tools by
  role, budgets, and which paths each sandbox can access. Frozen packages use `prepare` for
  their offline startup check.
- `researchrelay doctor` reports the local Python environment, Node, Pi and Claude CLI
  availability and versions, GPU information from `nvidia-smi`, whether PyTorch is installed,
  CPU affinity and whether a Slurm job ID is set. It does not test CUDA through PyTorch.

None of these commands calls a model.

## The two run loops

`researchrelay harness run --loop roles` (the default) runs `engine.Harness`.
`--loop single` runs `single.SingleAgentLoop`: one worker-model session scores numbered
snapshots through `respond` and explicitly selects one by writing its number to `final.txt`
and calling `respond` again. Its opening message states the run budget, and the opening message
and every score result state the run time left. It gets one notice at 10 % of the wall-time
budget if still live and without a selection. Delivery uses the selected snapshot and the task's delivery settings;
without a selection there is no delivery. Single-agent runs do not support resume.

The loops do not import each other. `harness/cli.py` assembles both from `task.py`, `runtime.py`,
`agents.py`, `evaluator.py`, and optional `gpu.py`; both also use `events.py` and task context from
`role_messages.py`. They share the run record format where the lifecycle is the same. Single-agent
runs have no planner, reviews, or finish-approval records.

### Multi-role loop

```mermaid
flowchart LR
    P[Planner] -- "candidate or study" --> W[Worker]
    W -- "candidate or optional study outputs" --> G[Generation sandbox<br/>when configured]
    W -- "submitted outputs when no generation" --> S[Scoring sandbox<br/>locked evaluator + private truth]
    G -- "generated outputs" --> S
    S -- "candidate score and reported metrics" --> P
    S -- "study evaluation, when present" --> R[Experiment reviewer]
    W -- "study evidence" --> R
    P -- "use a scored candidate" --> R
    R -- "revise" --> W
    R -- "finding or review outcome" --> P
    R -- "accept selected candidate" --> D[Delivery<br/>finalize on delivery inputs]
    D --> F[Finish reviewer]
    F -- "revise once" --> W
    F -- "approve" --> O[(delivery/)]
```

`engine.Harness` (`harness/engine.py`) drives the multi-role loop:

1. **Plan.** Each assignment has a `kind`, an `instruction`, and a `parent` (`0` for the fixed
   baseline). A study also has a `question`. A follow-up starts from its parent's `output/`, so
   an accepted study can lead to a candidate. When work is running or queued, the planner can
   end a planning turn with plain text or an empty proposal and wait for the next result.
   The `planning_end` event records `wait: true` and the text, if any. Proposal validation is in
   `task.parse_experiments`; reply schemas are in `pi-extensions/harness-bridge/respond.ts`.
2. **Execute.** Candidates produce task outputs. A successful evaluation finishes the experiment
   as `scored` and frees its slot; the planner receives the score and declared sub-metrics.
   Studies use the same workspace, tools, and budgets, including configured GPU jobs. They save
   evidence and submit a conclusion. If the study saves all declared task outputs in `output/`,
   it takes the same locked evaluation path as a candidate, including any development generation.
   A task that accepts paired predictions uses the same format and control files for either kind.
   Without the full set of outputs, the study skips evaluation. The reviewer checks each study
   immediately; an approved study is `accepted`, and the planner receives its finding together
   with any evaluation. Study messages present the task-reported evidence, including matched-control
   metrics declared in `report_metrics`, without the task goal verdict or scorer's candidate feedback.
   The worker conclusion and statement are labelled as written before the locked evaluation.
   Batch mode reports once the submitted batch finishes. Rolling mode reports new results as
   experiments finish and groups arrivals while the planner is busy. Once per run, the rolling
   wait also ends when only 10 % of the wall-time budget remains and there is no selection.
   The planner gets a normal turn even when no worker slot is free. The reminder explains
   that delivery requires a selection approved in finish review.
3. **Review on use.** Naming a scored candidate as a parent, delivery selection, or contribution
   claim triggers review.
   `_dispatch_ready` runs one review for a parent even if several children are waiting. Independent
   work can use the other slots. The host verifies the scoring fingerprint before review. State
   records `scored`, `under_review`, `accepted`, or `not_accepted`. Children start after acceptance;
   if the parent cannot be accepted, the host drops them and tells the planner. Invalid evaluations
   still go to review immediately. The `review_start` and `review_end` events record the
   `trigger`: `parent`, `selection`, `contribution`, `study`, or `invalid_evaluation`. The dashboard shows
   it in the Events list. A `revise` reopens the same worker and reviewer sessions, up to
   `max_worker_retries`. A repair of either kind reuses a valid evaluation when its fingerprint
   matches. The fingerprint covers declared outputs and other candidate files mounted for
   generation and scoring, including sidecars, with the documented cache and documentation
   exclusions. It records relative paths, SHA-256 file digests and symlink target text.
   Reuse keeps the original execution, skips generation and scoring, and emits a scoring span
   with `reused: true`. Its `scoring_end` event links to the original execution in `reused_from`.
4. **Stop and select.** Delivery can use the baseline or a candidate. Study evaluations are
   evidence only and are excluded from candidate rankings and delivery selection.
   If a selection cannot be accepted, the planner chooses again. The host never ranks or
   selects candidates. In rolling mode a stop while work remains validates and records the
   planner's provisional selection. The host drains admitted work until it finishes or only
   10% of the run time remains, whichever comes first. If all work finishes first, the planner
   sees the remaining results and makes its final decision. At the cutoff the host cancels
   unfinished research and uses the recorded selection for normal selection review (if needed),
   delivery and finish review, all within the same deadline. A request inside that window takes
   effect immediately. A deferred stop can select a scored candidate already under review; that
   review continues and counts as the required selection review. Cancelling another parent review
   before repair preserves its scored result. If a repair has started, its outputs and evaluation
   record stay as written, with a note that the repair stopped and the candidate is not eligible
   for selection. No output backup is made. A GPU cancellation error at the cutoff is logged and
   does not prevent delivery or finish review.
   Final shutdown still reports an unconfirmed GPU cancellation if it cannot establish the terminal state.
   Without an explicit stop and selection, budget exhaustion still interrupts the run without
   delivery. Tasks can declare contribution kinds and a command (`harness/plugins/contributions.py`). The first planner
   message includes the declared kind descriptions. After the selection is accepted, the
   plugin settles review-on-use for claimed candidates and sends a snapshot of the claims,
   experiments, full evaluations and measured costs to the command. The command
   decides task-specific merit; a claim cannot stand if its experiment was not accepted.
   A command pass records `checked` until wording review. A claim keeps its `statement`
   separately from `checked`, the command's reason or the finish reviewer's finding.
   `checked_attempts` identifies the scoring execution or study attempt behind each reference.
   Command failures and malformed output leave affected claims unassessed without changing
   the selection. Assessment runs are recorded by `contribution_assessment_start` and
   `contribution_assessment_end`.
5. **Deliver and finish review.** The host runs `evaluator.finalize` on the delivery inputs
   when configured; otherwise, it copies the declared outputs. The finish reviewer sees the
   candidate, delivery, execution facts and, for generated output, the generation request.
   Its first message also gives the path of the planner's selection rationale and, for each
   reviewed experiment, the paths of the worker response, review and evaluation records.
   It returns `verdict`, `feedback` and `goal_met` and may request an implementation repair.
   For pending claims, `harness/engine.py` finds the existing worker response, review, and
   locked evaluation files for each referenced experiment, and
   `harness/plugins/contributions.py` links them in the finish message. The reviewer judges `needs_review` claims from saved
   evidence. For `checked` claims it only checks whether the wording stays within the fact's
   scope, data, metric and comparator. A claim becomes `accepted` when its wording passes.
   The command's fact stays in `checked` and the review of its wording goes in `feedback`.
   The planner can correct or withdraw claims rejected at assessment or for overbroad
   wording in one follow-up turn. The planner sees the full reason from the command;
   task authors use it to say what was missing and what would qualify. Edited claims run through the command and, if needed, return to finish
   review without reopening delivery.
   After a successful delivery repair, the command reassesses claims that name the repaired
   experiment as their subject or comparator. The second finish review sees the updated facts;
   rejected claims keep the command's new reasons without another planner correction round.
   Claims unrelated to the repair retain their verdicts.
   Only an approved delivery is published, with an atomic directory rename to `delivery/`.

The budgets are run-wide: wall-clock seconds, experiment count (`candidates` counts both
kinds; repairs and deferred reviews do not admit new experiments), and model calls. In batch mode, concurrent
assumptions reserve non-overlapping slices and return unused calls when they finish
(`agents.PiAgents._claim` / `_release`). In rolling mode, all roles draw from the same
budget one call at a time (`agents.PiAgents._grant_call` and the `harness-bridge`
extension). During experiments, one call is kept for the planner to select a candidate
and one for finish review; planning turns leave one call for finish review. Delivery
generation does not spend model calls. CPUs are split into disjoint subsets, one per
assumption, and evaluations run on their worker's CPUs. Planning uses one CPU and does
not occupy a worker slot. Copy-only delivery checks the deadline between file chunks;
an individual filesystem operation can still block.

When a role settles without an accepted `respond`, the host gives it one reminder.
A planner's plain-text wait with pending work ends the turn without a reminder; answers to
worker questions still require a submission. A worker with background work stays open without
a reminder: the host checks its active GPU jobs and completion notices still in transit, and reads Pi's RPC
`extension_ui_request` / `setStatus` for `async-bash` (running jobs or results
awaiting delivery). The next completion notice can wake the worker. The role deadline
still applies. Once the worker settles with no background work, the ordinary reminder
rule applies. Callers of `PiAgents.act` can also supply a one-shot timed message for a live
session. Pi queues it as steering while running or starts a prompt if idle.

### Worker ↔ planner questions

A worker can call `ask_planner(question)`. Its session and resource group stay held
while it waits; other assumptions keep running. The host sends the experiment number,
question and time remaining in the run inline to the planner, whose session already has the
assignment. The planner submits `response: {answer: "..."}` with `respond`, and the host
returns the answer to the waiting worker.
The engine queues questions and handles the next one after the previous tool call returns.

### Worker GPU jobs

An optional runtime `gpu` section adds `run_gpu`, `gpu_status` and `gpu_cancel` to
workers only. The GPU tool definitions and handlers are loaded only when configured.
The tools use the same bridge as `respond` and `ask_planner`. Admission creates a record
and returns a job ID; a run-wide background manager submits and tracks the job through
`GPUBackend.submit`, `poll` and `cancel` (`harness/gpu.py`, `harness/gpu_backends.py`).
Run assembly creates the manager and gives it to the engine, which attaches its handlers to
worker turns. The engine also restores GPU jobs and cancels them when a worker or run ends.
`gpu_status` returns a snapshot immediately, including finished jobs. `gpu_cancel` waits
for a confirmed terminal state. In `pi-extensions/harness-bridge/gpu.ts`,
one internal request per job waits for a terminal state in the background. The extension
sends the job ID, state, exit code, timings and log paths as a Pi steering message, which
reaches the worker between tool batches or starts a turn if it is idle. On startup the
extension re-arms jobs from the current list, skipping notices already in the session.
The `BACKENDS` registry in `harness/gpu_backends.py` selects a backend for validation and
execution. Slurm submits one single-node job per request and groups jobs with known IDs into one
status query no more often than every 15 s. If `sbatch` returns neither a job ID nor a
definite rejection, the manager calls the backend's optional `lookup`; Slurm searches the
queue and accounting by job name. The job remains active with state `unknown` until the manager recovers its ID
or both queries report it absent after the accounting grace period. The local backend
queues work until the current run's GPUs are free. Local CPU admission and launch use
the GPU manager's CPU affinity, which is shared with the run. If launch recording fails, the backend
stops and reaps the child. On local cancellation it waits for the process group to exit,
escalating from SIGTERM to SIGKILL if needed, before releasing the GPUs.

Both backends require `max_gpus_per_job` and `max_minutes_per_job` and cap requested CPUs
and host RAM according to `cpus_per_gpu` and `memory_per_gpu`. The worker's startup message
combines the CPU and memory summary (`harness/worker_resources.py`) with the limits and
resource note provided by the GPU manager and active backend. The planner's opening message
adds the configured GPU job limits and states whether a run-wide GPU-hour cap is set
(`GPUJobs.planner_resource_message`). Three
admission caps are independently optional: `max_gpu_hours` for the whole run,
`max_jobs_per_experiment` for total admitted jobs per experiment, and
`max_running_jobs_per_experiment` for unfinished jobs per experiment. Omitting a key
leaves that cap unset. See [worker GPU jobs](writing-a-task.md#worker-gpu-jobs)
for accounting details.

GPU jobs read the live experiment directory. Their records describe execution: command,
resources, timings, state, exit code and log paths. The scoring fingerprint identifies
submitted work.

On the compute node, `harness/gpu_runner.py` resolves `CUDA_VISIBLE_DEVICES` against the
UUIDs and indices that `nvidia-smi` reports inside the job. It maps each UUID to its
physical device minor using `/proc/driver/nvidia/gpus/*/information`. It uses the existing
`agentbox.py` builder with the worker's writable experiment directory, read-only shared
`/work`, public materials and `/opt/venv`. The job gets only its GPU device nodes,
NVIDIA control/UVM nodes, a read-only `/sys` (CUDA needs it to initialize) and a
`CUDA_VISIBLE_DEVICES` selection. It has no Pi profile, provider socket, network or
evaluator-only inputs.

Worker submission, experiment shutdown and run shutdown request cancellation of
unfinished jobs and wait for the backend to report a terminal state. Scoring waits
for this confirmation. A failed status query leaves the jobs active for the next
poll. If cancellation is acknowledged but still unconfirmed after 90 seconds, the
manager reports an error and retains the active record and handle. Once run shutdown
starts, worker cleanup waits for the same cancellation result for its own jobs
without retrying.

A run shutdown with GPU cancellation still pending can be continued once the role
and scoring sandboxes are closed. Start only one continuation while the source has
pending GPU handles. On resume, the manager reattaches to active jobs
by saved handle, or by job name for Slurm submissions without a saved handle, and marks
absent jobs lost. Reattached jobs retain their original
mounts. The continued worker can read results
under the read-only `previous_workspace` path returned by `gpu_status` and copy any
needed artifacts into the new experiment directory. Finished-job logs are copied to
the new experiment directory.

## Sealed evaluation

Every program the harness runs on a candidate's behalf runs in its own sandbox
(`harness/evaluator.py`, `EvaluatorRunner._execute`). The argv is fixed by the task, never
composed by a model.

| Sandbox | Mounted read-only | Sees private truth | Network, credentials, research tools |
|---|---|---|---|
| Generation (`evaluator.generate`, `finalize`) | candidate, public inputs (finalization adds or replaces inputs via `delivery_inputs`), request | no `private_inputs`; finalization may see development targets explicitly supplied as `delivery_inputs` | no |
| Scoring (`evaluator.command`) | candidate, public inputs, evaluator directory, generated outputs when present, `private_inputs`, request | **yes** | no |
| Contribution assessment (`contributions.command`) | selected candidate, public inputs, evaluator directory, `private_inputs`, request | **yes** | no |
| Research roles | public inputs, `/materials/baseline`, shared `/work` | never | model socket and optional logged proxy |

The scorer receives `/inputs/request/request.json` and writes `/work/result.json`. Tasks that
execute candidate code during development use `generate`; the trusted scorer reads artifacts
without executing candidate code. Declared outputs must resolve to files.
An evaluation is a JSON object
`{valid, score, passed, metrics, feedback}` (`task.Evaluation`). An invalid candidate scores
`null`. Failed development generation and evaluator terminations by the memory guard return
invalid evaluations. Sandbox startup errors, ordinary scorer crashes and malformed scorer
results stop the run. The optional contribution command runs from `/inputs/evaluator`, with the
same request and result file paths as scoring. Its argv and kind declaration are part of the
saved evaluation contract, and its code is covered by the same evaluator directory digest.
Assessment is optional and has no role in choosing or approving the delivery.

Without a finalize command, delivery copies the selected candidate's declared outputs.
A failed finalizer or missing finalizer output can use the final repair. Workers receive the
missing artifact's name or Python frames and exception class, without raw delivery stderr
or exception text.

`Task.load` and `harness freeze` reject overlaps between private scoring inputs and
public inputs or the baseline. Public inputs, the baseline and delivery inputs also
cannot contain or sit inside the evaluator directory. Finalization can receive a
development target named in `delivery_inputs` even when scoring uses the same file as
a private input (as VEC T1 and research T2 do). Those delivery-only mounts are absent
from research roles and development generation. The VEC evidence audit checks recorded
role mounts against private paths (see [audit plugins](#offline-audit)).

### Statistical gates are task policy

The core treats `score` as a number to report and shows `passed` as `goal met` or `goal not met`
for valid evaluations, followed by any evaluator feedback. The finish reviewer decides the
run's `goal_met` separately. A task that wants a stricter definition of improvement implements
it in its scorer. `examples/vec/t1_score.py` is one example. It pairs candidate and baseline over 10 training
and generation seeds × 10 scoring subsamples. It averages within generation seed and reports
a 95% t interval of the seed-level gain. `effective_improvement` is true only when the lower
bound is above zero, and below that the reported score is clamped to the baseline's. The VEC
T2/T3 board scorer reports a row per forecast case and seed. Prepared tasks use one forecast
per board so reviewers and the offline audit can compare rows by board and seed. Duplicate
keys are unavailable for those paired comparisons.

## Roles and sessions

Roles are Pi coding-agent processes (`harness/agents.py`, `harness/role_runtime.py`), each
in its own bubblewrap sandbox with fixed directories:

| Shared path | Writable by |
|---|---|
| `/work/planner/` | planner |
| `/work/worker_reviewerN/` | worker of experiment N |
| `/work/finish_reviewer/` | finish reviewer |

Every role can read the shared `/work` tree. The experiment reviewer has read-only access
to all of `/work` and inspects the outputs, checks and evaluation saved by the worker and
host. It uses scratch space for its own calculations. The host saves the accepted review
in the experiment directory as `review.json` for the worker. The review message names the
parent and links the worker response.
For a candidate it includes the score, task goal verdict and evaluation file when available.
For a study it shows the worker's conclusion and evidence and, when evaluated, links the locked
comparison without the task goal verdict. When the saved files
permit it, the reviewer recomputes the key statistic and says which numbers it recomputed and
which it only read. The parent is labelled as the starting point of the work; the control
the result is compared against is whatever the worker's summary and response name.
The finish reviewer sees the selected candidate and staged delivery read-only.
Credentials and private truth are never under `/work`.

The engine composes plain-text messages in `harness/role_messages.py`. A fresh role gets
its assignment and task guidance; only the planner gets run-wide limits. Worker assignment
and repair messages include a fresh estimate of the run time remaining (`harness/engine.py`,
`run_role`). Updates reuse the session context. A planning update includes new scores, review
verdicts and findings with links to full evaluations, plus only the experiment numbers for
active and queued work.
The structured request journal and bookkeeping stay in `agents/<role>/host/` for the
dashboard, audit and resume. Roles receive their messages without a journal mount.

Session reuse keeps context without idle processes. The planner keeps one logical session.
In batch mode its process closes while workers run. In rolling mode it can stay open
between notifications. A worker question can reopen it from the same native Pi session
on the worker's resources; questions and planning turns never run concurrently. Each
experiment's worker and reviewer keep their own sessions across repair rounds. Each mounts
only its own directory from `sessions/worker_reviewerN-worker/` or
`sessions/worker_reviewerN-reviewer/` at `/pi/shared-sessions`. Resume copies the sessions
into the new run except for experiments restarting with empty workspaces (`resume.Resume.copy_to`).
The engine supplies the message, response validator and host tool handlers for each turn.
The `respond` tool registers a schema for the role and the host validates and saves each response. Rejection returns the validation
error to the same model turn for correction; formal review repairs are separate. An accepted
standalone `respond` ends the turn using Pi's native tool termination flag. If the turn
ends without an accepted submission or provider error, the host prompts once more in the
same session, within the existing budgets. The evaluator runner records the experiment number
in its lifecycle events; the supplied baseline is experiment 0.

The `harness-bridge` Pi extension sends host-backed tools over one channel: a native
`harness_tool_request` entry records the tool name, call ID and arguments. The role runner
dispatches by name and returns the result to the pending tool through a native command,
without a model call. `harness/agents.py` retains an early `tool_execution_end` for a still-queued
bridge request and skips that request when dequeuing, so a cancelled tool cannot block later calls.
The call is tracked from the start of handler execution, including during budget updates that
poll Pi after a nested planner answer.
The extension also rewrites the generic Pi system-prompt preamble
for research roles through a request hook. The rewrite is deterministic and leaves Pi's
installation and global configuration untouched.

## Isolation and resources

- **Sandbox** (`agentbox.py`, `role_runtime.py`): bubblewrap with new user, PID, IPC, UTS and
  network namespaces and `--die-with-parent`; inputs are bind-mounted read-only. Each handle
  owns one PID namespace and its shutdown, and records the exit status and reason when its
  process tree is gone. `agents/<role-folder>/host/paths.json` records the latest launch's
  sandbox mounts and CPU set.
- **Network** (`netproxy.py`, `modelrelay.py`, `netfwd.py`; shared log writer in `common.py`): a role sandbox has no route of
  its own. A host-side model relay on a Unix socket forwards requests to fixed endpoints:
  HTTPS for Codex, DeepSeek and Anthropic, and HTTP on host loopback for local GLM. Tools
  reach public hosts through a separate proxy when `network: "logged_proxy"` (the default)
  is enabled.
  `network_allowlist` restricts the proxy's TCP destinations. For HTTP the proxy forwards the
  client's Host header. For HTTPS CONNECT it does not inspect the TLS application hostname.
  The proxy and credential relay share the role's `logs/network.jsonl`. Plain HTTP proxy URLs
  contain only the scheme,
  host, port and path. Model relay records include upstream host, time and body byte
  counts. Failures record the step and exception class, without headers, payloads or
  exception messages. Before response headers, upstream connection failures return a
  retryable 502; a missing or unusable host credential returns a non-retryable 403.
  Role teardown shuts down active model connections and waits for relay request threads
  to exit; streams have no separate idle timeout.
- **Credentials**: All built-in providers keep credentials on the host. Pi gets placeholders
  in its private `/pi` config, outside the shared `/work` tree. The relay inserts the real
  credential when forwarding each request: `Authorization` with a Bearer token for Codex,
  DeepSeek and local GLM, or `x-api-key` for Anthropic. The role can read the web search
  settings seeded at `/pi/web-search.json`; do not put credentials in those settings.
  For `pi-web-access` on Codex roles, `providers/codex.py` enables `openaiUseProviderBaseUrl`
  in the role's copy for standard OpenAI Responses search when Codex is the first Pi
  auth provider. The search then uses the same local Responses endpoint and host account
  as model calls. Explicit endpoint or transport choices and the configured search order
  and fallback rules stay unchanged. Anthropic's model relay does not authenticate OpenAI
  search; with `openai` then `exa` and no OpenAI credentials, `pi-web-access` skips OpenAI
  and uses Exa when available. Evidence export redacts known tokens.
- **Memory** (`memguard.py`): roles and evaluations share the job's memory limit. When
  anonymous and shared memory reach 90% of it, the guard stops the largest killable process
  tree. Pi, bubblewrap, the launcher and the forwarder are protected. The owning role gets a
  fixed steering message; a stopped evaluation returns invalid with the reason. Guard
  events and feedback name the executable and, when identifiable, the script, using only
  their base names and no other arguments. Run assembly creates one guard; each runner
  watches its own sandbox leaders and supplies its own event callback. The guard can be
  turned off with `memory_guard: false`.

## Long unattended runs

- **Transient errors**: Pi's native retry, same account and model, up to 12 attempts with
  exponential back-off from 10 s capped at 15 minutes (about 96 minutes in total), enough to
  ride out network outages (`agents.py`, the `retry` settings). Each attempt counts against
  `model_calls`.
- **Provider errors left after a turn** (`harness/agents.py`): in both the roles and single
  loops, if Pi still reports a provider error and provider-specific recovery does not handle
  it, the host resends the current prompt in the same native session without restarting Pi.
  The host uses the same back-off and allows up to 12 additional resends per role request,
  stopping if the next delay would reach the run deadline. Each resend counts against
  `model_calls` when it makes a model call and records a `provider_retry` event with the error
  text, attempt number, and delay. Exhaustion returns the last provider error to the caller;
  provider recovery errors such as failed auth refresh remain final.
- **Quota exhaustion** (`providers/codex.py`): Codex lists accounts as `auth_file` +
  `auth_fallbacks`. Its run-scoped recovery policy owns account selection and cooldowns,
  records recovery events, and asks the role runner to restart with a note when needed. On a usage-limit error the run switches to the next account and resends
  the same request in the same native session. When every account is exhausted, the
  affected roles wait for the reset time or retry every 15 minutes if no reset time is known.
  Waiting counts against the wall-clock budget. Events record the account directory name only.
- **Local Anthropic spend cap** (`providers/claude.py`): set
  `RELAY_CLAUDE_SPEND_LIMIT_USD` to a positive USD amount to enable the cap and ledger.
  On each live `research_model_call` end entry, the host passes Pi's model ID and
  reported USD total to the role's `ProviderResources.on_call` hook (a no-op by default).
  The Anthropic provider appends the amount to its host-only ledger
  (`RELAY_CLAUDE_SPEND_FILE`, default `<key file>.spend.jsonl`) and supplies the generic
  relay's `allow` predicate. The relay returns 403 once the recorded total reaches the cap.
  Calls admitted before the host records the completions can take the total over the cap.
  A call with no cost reported to the host is not counted.
- **Token refresh** (`providers/codex.py`): the relay reads the current access token from the
  active account file for every request. On an authentication failure the host rereads the
  account file and restarts the role once in its native session. When the token cannot cover
  the remaining budget plus the one-hour margin, the host asks Pi's OAuth resolver to
  refresh the exact configured account file under a lock, without running inference.
- **Resume** (`harness/resume.py`, `cli.py --resume-from RUN [--extra-seconds N]`): an
  interrupted run can continue in a *new* directory without modifying the source if it wrote
  a closed, current-format `result.json` before selection or during the initial delivery
  and finish review. Scored candidates retain their evaluations and can be reviewed on use
  after resume. A pending parent or selection review continues before the dependent work or
  delivery; running out of time does not accept the candidate.
  Resume requires the saved `runtime-config.json` and a matching `evaluation-contract.json`.
  The contract checks evaluator settings, input locations, whether a baseline is configured,
  and a SHA-256 of evaluator files by relative path and contents. It skips Python bytecode
  and does not hash data inputs.
  Ctrl-C, SIGTERM, and reaching the time budget can close a run; a host killed outright by
  SIGKILL or a node failure cannot be resumed from `state.json`. Interrupted repairs are
  unsupported. An interrupted run with a recorded selection must pass selection
  verification before a continuation directory is created. The continuation then retries
  initial delivery and finish review without replanning. If the run has a configured
  baseline, resume requires its recorded evaluation; start a new run if initial scoring
  was interrupted. Sessions, request history, evaluations and budgets are carried over.
  A continuation that fails to restore its checkpoint does not write a new `result.json`.
  A candidate without a matching evaluation fingerprint cannot be selected. An unfinished
  worker's response is reused only if valid, including the declared outputs for a candidate.
  Otherwise the worker continues from a nonempty native session file, or restarts with an empty
  workspace. Resumed roles get an interruption message before their normal pending notification. Batch mode uses the saved planner notification count; rolling mode
  keeps queued work and acknowledged experiment IDs. Time extensions are recorded
  cumulatively in `state.json`. The engine restores the checkpoint next to where it
  writes state; the resume loader validates the source and copies the retained files.

## Relay across runs

A run ends with its outputs, raw trajectories and delivery; the harness does not rewrite task
material. The task layer carries progress forward between runs. The optional VEC example
shows one way to do this:

- `examples/vec/build_baseline.py` packages a reviewed experiment as a new **baseline
  package**. It records the source run, experiment, scores and review. A model then rewrites
  the docstrings and method notes for first-time readers. The tool accepts replacement Python files
  only when their ASTs match after docstrings are removed. Only the top-level `METHOD.md` and
  `README.md` can also be replaced; runtime sidecars are kept byte-for-byte. If the optional
  `scoring_end` event is missing, the operator can supply `--scoring-execution` for a saved
  matching result in the segment that recorded the candidate's development generation.
- The next run's prepare script mounts that package as `/materials/baseline`, and closeout
  findings become task notes and role guidance.

The CLI exposes offline deployment packaging separately from the run lifecycle:

- `harness freeze` (`deploy/freeze.py`) uses `harness/runtime.py` for configuration and planning
  and defaults to the bundled template in `deploy/slurm/`. It builds a read-only package: exact git
  export of the source, task and evaluator code, runtime, model snapshots, deployment script
  and validation logs. Evaluator code outside the export is copied into the task directory
  with executable bits preserved and evaluator symlinks dereferenced. The copied baseline
  preserves symlinks without copying their targets. The CLI uses the package root for saved
  evaluation-contract paths so they can reference both `task/` and `source/` after relocation.
  `--reuse` reads deployment settings
  from the reused package's `deployment.json`. External inputs can remain path references.
  Declared public input roots are resolved before validation, as in direct runs. Small Markdown
  and JSON files under those directories are archived by declared input name outside the role
  mounts, without a separate copy of nested inputs. Freeze never submits a job or loads
  provider credentials. Keep credentials and private answers out of tracked source and
  public inputs: the Git export is an exact copy.

## Events, accounting and audit

- **Events** (`harness/events.py`): every line of `events.jsonl` has a UTC `timestamp` and a
  `type`. Lifecycle pairs (`planning_*`, `worker_*`, `generation_*`, `scoring_*`, `review_*`,
  `delivery_*`, …) carry `status` and error type. Generation and scoring spans track
  sandbox execution; `scoring_result_invalid` records a validation failure after a scorer
  exits successfully. The scoring spans identify the experiment by number. Phase snapshots and
  run history retain the evaluation along with its experiment `kind`, including `study`.
  For a deferred stop, `phase_snapshot` with phase `stop_deferred` carries `selection_number`.
  At the cutoff, `experiment_cancelled` records `experiment`, `kind`, `started` and
  `reason: deferred_stop` for each cancelled item, including queued work that never started.
  End events for cancelled spans carry `status: cancelled`, distinct from errors. Cancellation
  uses normal role, evaluator sandbox and GPU cleanup without closing the executors needed by
  finish review. `deferred_stop_gpu_cancel_failed` records the `experiment` and `message` when
  cutoff cleanup cannot confirm GPU cancellation; job-specific failures still emit
  `gpu_job_cancel_failed`.
  A `host_message` includes its request line and the appended role prompt in `system_prompt`. Those records and the role trajectory describe the context for
  each role turn. Pi's native system sections and request-time extension edits are separate.
  Event writing is best-effort and never changes a run's outcome.
- **Accounting** (`pi-extensions/harness-bridge/accounting.ts`): the host supplies the
  selected model's Pi API in `role.json`. The extension loads the API's stream implementation
  and logs Pi's usage (input, output, cache read and write, reasoning), cost and the runtime's
  price table for each completed model request. `harness audit` sums them per role,
  experiment and model, using the responding model and its prices when a fallback is
  recorded. Cache hit rate is `cacheRead / (input + cacheRead + cacheWrite)` over measured
  requests. When no usage was recorded for a group, the dashboard shows unknown token totals;
  the offline audit prints zeros with zero usage records. Use the usage-record count to distinguish
  missing measurements from measured zeros. Costs are API-equivalent list prices, which
  subscription accounts do not actually pay.
- <a id="offline-audit"></a>**Offline audit** (`harness/audit.py`, `harness/builtin_audit.py`):
  `python -m researchrelay.harness audit --run RUN [--plugin FILE.py|module ...]` writes a new
  timestamped report directory and never runs candidates, scorers or models. The built-in
  audit reads each trajectory and native session once per segment. It reports per-experiment
  scores and repairs, contribution counts by kind and status, timing, model latency, provider
  errors, tool usage, literal writes
  outside each role's workspace, and continuation accounting. Continuations sum counts
  and list interruption gaps; each segment keeps its own tool table. Missing measurements
  stay unavailable. The dashboard and audit share timing helpers in `harness/events.py` and
  stored-file readers in `harness/runfiles.py`. Only the dashboard uses old-layout fallbacks.
  Assistant errors come from the current segment's trajectory,
  including errors before a provider stream starts. Recorded bridge entries identify calls
  dispatched to the host. Polling counts include `gpu_status` calls
  with no job ID as list-all queries; per-job polling counts require a nonempty string ID.
  Background bash starts are counted per role from recorded job acknowledgements,
  then matched by role instance and job ID to native Pi
  `async_bash_result` notifications. Successful completions, failures, cancellations and
  unavailable outcomes are reported separately from tool-call errors. Bash status 1 from
  `diff`, `cmp`, `grep`, `rg`, `test` or `[` is listed separately from errors, including after
  a leading `cd ... &&`, environment assignments or `timeout N`. Task plugins add domain
  statistics; `examples/vec/vec_audit.py` adds paired-seed gains, parent lineage, source
  diffs and static evidence of attempted reviewer invocations. A command match does not
  establish successful execution.
- **Evidence export** (`evidence.py`, `examples/vec/evidence.py`): secret scanning and redaction
  for archived files. Known secrets come from the environment and credential files supplied
  by registered providers, including configured Codex accounts. The scanner also checks token
  shapes. The VEC packager additionally replaces home
  directories, user and project names, emails and team IDs. It rescans the finished package
  and refuses to finish while any hit remains.

## Dashboard

`python -m researchrelay.dashboard` serves a read-only page on `127.0.0.1` for live and
finished runs: score and timeline per experiment, the experiment graph written at closeout,
contribution claims and their status, sessions, model usage and cost, events and
the effective mounts of every role (`src/researchrelay/dashboard/`). The prompt view shows the
sections stored in each role instance's session. The harness-bridge extension replaces Pi's preamble
before sending the prompt. The session view labels each host message as a request, a worker
question or the reminder, shows GPU completions as notices, and displays the host's verdict
on each `respond`. An outline beside the log lists
the host messages and tool calls, with codemode's own calls from its result details. Role settings and limits come from the run directory's
`runtime-config.json`, with the wrapper's `runtime.json` as a fallback for finished older runs.
Relative model catalog paths are resolved next to the runtime file that declares them. The
session reader looks inside the run itself for planner and finish-review sessions, so an
archived copy can be opened without the original run. Session paths must resolve inside
the run they belong to.
For a resumed run, experiment results, timing, and GPU jobs follow the latest segment and its
ancestors; the segment logs and model-usage totals still cover all branches. A baseline delivery repair does not use an experiment slot. GPU durations without
a confirmed end on a closed run are partial, measured through the last recorded observation.
The dashboard scans the directories supplied by `--runs-dir` before serving. A duplicate name
makes the affected runs unavailable by name; the list reports the conflicting paths and
unrelated runs remain accessible. The live dashboard does not require sign-in; loopback is
shared with other users on a multi-user host. Use an SSH tunnel for remote access.
`--snapshot DIR` writes a single self-contained HTML
file and shortens many host paths by default. Explicit run paths select only their continuation
groups, and every requested path must match. Review the file for sensitive content before sharing.

### Experiment graph file

The Graph view draws how the experiments of a finished run build on each other. The dashboard does
not derive it from run data; whoever audits the run (closeout) writes it to
`<dir>/<name>-closeout/experiment-graph.json` beside the run directory `<dir>/<name>`, which is
never written to (`dashboard/model/graph.py`, view in `web/js/views/graph.js`). Without the file
the view says so: the run is still in progress, or no graph has been written. A file that cannot be
drawn shows a one-line error; optional fields that are malformed are dropped and listed as warnings.

The view is a tree table: one row per experiment under its parent (children in number order), with
the selected experiment's parent chain drawn heavier. Each row shows the family, the method and what
it was compared with. A shared axis shows each candidate's score and the verdict against its own
control (filled when accepted by review). A study shows its conclusion on the row and any locked
score and paired comparison in its details, off the candidate score axis. The
baseline is a reference line on the axis. A time column between the method and the score shows each
experiment from dispatch to end on an axis shared by all rows, with a later review (review on use)
as a separate mark. These times come from the run's own records (the whole-experiment and review
spans the Timeline view reads, `graph_times`), not from the file; without usable times the column is
left out. Other relations are chips on the target row, explained in the legend below the table.
Hovering a row highlights its related rows and draws a line at its dispatch time. Clicking a row (or
Enter) pins it, fades rows whose results were not in by that time and opens its full text and
relation notes; a second click, a click elsewhere or Esc unpins it. Text fields are shown as written.

| Field | Required | Meaning |
|---|---|---|
| `version` | no | `1` |
| `baseline_score`, `selected`, `best` | no | baseline score; delivered candidate; best-scoring candidate |
| `note` | no | short remark shown under the table, e.g. why the best score was not delivered; the legend already explains the fields |
| `experiments[].number`, `.parent`, `.kind` | yes | positive integer; parent number, `0` for the baseline; `candidate` or `study` |
| `.status` | no | `scored`, `under_review`, `accepted` or `not_accepted` |
| `.score` | no | evaluator score, higher is better; for a study, shown as evidence |
| `.control`, `.control_gain` | no | paired comparison with the experiment's own control: `better`, `indistinguishable` or `worse`; gain in percentage points |
| `.conclusion` | no | study result: `supported`, `refuted` or `inconclusive` |
| `.family`, `.method`, `.versus` | no | method family (the column); short description of what was tried; what it was compared with or started from |
| `relations[].from`, `.to`, `.type`, `.note` | `from`, `to`, `type` | links the parent field does not carry, from the planner's records; `to` is a list, shown as a chip on each target row. Chip per type: `finding` "after study N" or "after result N" (its result shaped the experiment or when it was sent), `study_to_candidate` "full run of study N", `transfer` "method from N" (method taken from another line), `starts_from` "code from N" (reuses code or settings), `member` "blends N" (other members of a blend), `recipe` "same recipe as N" |

```json
{
  "version": 1, "baseline_score": -16.5, "selected": 3, "best": 3,
  "experiments": [
    {"number": 1, "parent": 0, "kind": "study", "status": "accepted", "conclusion": "supported",
     "score": -15.6, "control": "better", "control_gain": 0.2,
     "family": "kernel regression", "method": "Update the metric once from output gradients",
     "versus": "control keeps the original metric"},
    {"number": 2, "parent": 0, "kind": "candidate", "status": "scored", "score": -15.9,
     "control": "indistinguishable", "control_gain": 0.04, "family": "kernel regression",
     "method": "Group features only in the last stage", "versus": "control is the existing model"},
    {"number": 3, "parent": 2, "kind": "candidate", "status": "accepted", "score": -15.7,
     "control": "better", "control_gain": 0.28, "family": "kernel regression",
     "method": "Study 1's metric update on the full training set", "versus": "control is experiment 2"}
  ],
  "relations": [{"from": 1, "to": [3], "type": "study_to_candidate", "note": "rerun on all data"}]
}
```

## Files of a run

| Path | Contents |
|---|---|
| `state.json`, `result.json` | status, history (including evaluation when present and `kind` for each experiment), selection, optional contributions, budgets, quota waits |
| `events.jsonl` | typed lifecycle events |
| `run-plan.md`, `runtime-config.json`, `task-view.json` | what was approved and what roles saw |
| `evaluation-contract.json` | host-only evaluator settings, evaluator file digest, input paths, and baseline presence required for resume |
| `work/` | the shared research tree above |
| `evaluations/execution_N/` | each generation, scoring and assessment sandbox: request, outputs, logs |
| `gpu-jobs/<job-id>/` | optional host-only GPU launch spec and record; job logs and a reviewer copy inside the experiment directory |
| `agents/<role>/` | per-role Pi home, logs, host bookkeeping, mount snapshot |
| `sessions/` | native Pi sessions, kept outside the shared tree |
| `delivery/` | the published selection, after finish approval in multi-role runs |
