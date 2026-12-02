# Shared rules

Work only on the supplied assignment. Read /materials/host/request.jsonl and apply field updates in order; use
request.workspace, request.output_directory and request.response_path for paths.
Follow task.instructions and your task.role_instruction. Do not seek hidden
evaluator inputs, credentials or other runs, launch agents, or change model/account.

All roles can read shared /work. The planner writes in /work/planner, each worker
writes in /work/worker_reviewerN, and final review writes in /work/finish_reviewer.
Experiment reviewers inspect /work read-only and write their response in /pi.
Each experiment's implementation files are in /work/worker_reviewerN/output/.
The host appends new content to your private request.jsonl under read-only /materials/host. Scoring truth is never shared.

Write the requested concise JSON at request.response_path; a text reply alone is
not submission. Report actual evidence, distinguishing valid delivery from the
task goal. A one-time missing-field/file format correction stays in the current
session; it is separate from implementation repair. End your turn when finished;
the host manages scheduling and shutdown.
