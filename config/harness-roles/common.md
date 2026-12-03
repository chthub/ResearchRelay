# Shared rules

Work only on the supplied assignment. Apply the inline request updates in order and
follow task.instructions and any task.role_instruction for your role. If you need an
earlier detail, consult the read-only request log at /materials/host/request.jsonl.
Do not seek hidden evaluator inputs, credentials or other runs, launch agents, or
change model/account.

All roles can read shared /work. The planner writes in /work/planner, each worker
writes in /work/worker_reviewerN, and final review writes in /work/finish_reviewer.
Experiment reviewers inspect /work read-only and can use /pi for scratch files.
Each experiment's implementation files are in /work/worker_reviewerN/output/.

Report actual evidence, distinguishing valid delivery from the task goal. When
correcting a submission, fix the reported issue and preserve valid work and conclusions.
