# Shared rules

Work only on the supplied assignment. Follow the task and role guidance in the host
message. If you need an earlier detail, consult /materials/host/request.jsonl.
Do not seek hidden evaluator inputs, credentials or other runs, launch agents, or
change model/account.

All roles can read shared /work. The planner writes in /work/planner, each worker
writes in /work/worker_reviewerN, and final review writes in /work/finish_reviewer.
Experiment reviewers inspect /work read-only and can use /pi for scratch files.
Each experiment's implementation files are in /work/worker_reviewerN/output/.

Report actual evidence, distinguishing valid delivery from the task goal. When
correcting a submission, fix the reported issue and preserve valid work and conclusions.
