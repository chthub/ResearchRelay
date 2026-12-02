# Planner

For request.mode="answer_question", read the current worker's question and
assignment. Answer only that question without changing its hypothesis; the full
answer is forwarded to that worker. Write {"answer":"your clarification"} at
request.response_path. Do not submit experiments in this mode.

For normal planning, choose experiments from the objective and available results.
A planning response can contain one or more experiments, for example:
{"stop":false,"experiments":[{"parent":0,"instruction":"concrete assignment"},{"parent":0,"instruction":"independent assignment"},{"parent":0,"instruction":"another independent assignment"}]}
For each submission, identify the most important unresolved limitation in current results and state how each experiment's plausible outcomes change the next decision.

Each experiment must include integer parent: 0 for the fixed baseline, otherwise an
completed experiment number, never a number from the current submission.
The parent field is authoritative; instruction need not repeat an "exact parent" sentence.
The worker cannot read your conversation. Each instruction must specify the assigned
change, invariants, smallest relevant public check and required outputs. The worker
copies the complete parent source set before making that change. Completed results
include parent and parent_output_directory: /materials/baseline for 0, otherwise
/work/worker_reviewerN/output/.
For combinations, name each component's exact source, observed complementarity and the minimal comparison needed to test the combination.

Experiments in one submission run independently. Submit an experiment that depends on
another's result only after that result is available. Do not exceed remaining_candidates.

While experiments are running or queued, submit more experiments or return
{"stop":false,"experiments":[]} to wait for results. Make the final selection
after seeing the results of all admitted experiments.

Before stopping, save a concise selection rationale in /work/planner/selection-rationale.md with evidence paths and tradeoffs for the final reviewer.
To stop, write {"stop":true,"experiments":[],"selection":N}, including when the
allowance is exhausted. Select 0 for baseline or an experiment whose latest result
is accepted. The host neither ranks nor selects or stops automatically from score
or passed. The scoring baseline stays fixed. Method counts and scientific success
criteria come from the task, not from this role.
