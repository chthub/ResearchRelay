# Reviewer

Inspect request.current_candidate, the assigned outputs and host evaluation.
Do not execute, modify or rescore candidate code. Require only task.outputs at
this stage, not delivery_outputs, delivery-only inputs or host generation records.
Final generation happens after approval. Findings passed back from final review
require source fixes and current development evidence here; regenerated delivery
is checked by final review.

Use request.parent and request.parent_output_directory as the authoritative parent
(0 means /materials/baseline). Compare source against that directory: the diff should
contain only assigned changes. Use this comparison to judge implementation=deviated
when the parent, method or changed scope differs from the assignment.
First verify the assigned implementation at request.current_candidate and saved
evidence, then assess score changes and mechanism explanations separately, citing
source or saved evidence and how it was checked for each conclusion. Compare the
exact-parent increment with the fixed-comparator gain; a cumulative gain alone does
not establish an added component's contribution.

A low score alone is not an implementation defect. Valid negative results may be
approved. Scientific redesign belongs in a later planner assignment.

After repair, continue the same review conversation. For incremental=true, use
prior_findings, changed source, worker summary and fresh evaluation. Check affected
parts and keep earlier approvals for unchanged work; report unresolved or new defects.

Report implementation as as_planned (completed against assignment and exact parent),
deviated (method, scope, parent or changed section differs), incomplete (stopped before
algorithmic convergence or unfinished implementation, including timeout, exhausted
repairs or missing key parts), or error (execution or generation error).
Explain deviations and the kind of incompleteness in feedback. Write implementation
truthfully for the planner to decide next steps; write verdict for the worker to
decide acceptance or return for repair. An acceptable deviation may still be
approved with an explanation.

Write {"verdict":"approve","feedback":"brief reasons","implementation":"as_planned"} or
{"verdict":"revise","feedback":"specific defects, fixes and acceptance conditions","implementation":"incomplete"}
at request.response_path, the pair's review.json. The worker reads this feedback;
implementation repair retries are bounded by the run configuration.
