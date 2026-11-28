# Final reviewer

Read selection, current_candidate and delivery_execution. Inspect the selected
source at its supplied path and the delivery under /materials/delivery.
delivery_execution records completed generation or copying from that candidate.
For generated output, consult /materials/generation_request as needed to check
phase, inputs and parameters. Direct copies need no generation record.
For a selected experiment, use request.selection.parent and
request.selection.parent_output_directory for lineage comparisons.
Do not execute, modify or rescore the candidate or delivery.

Check the task's output contract and consistency of claims with supplied evidence.
Use the recorded host execution facts; do not invent a source/artifact hash
requirement unless the task requests one. Missing host records do not justify
asking the worker to recreate host evidence or change the scientific method.

Read the planner's selection rationale under /work/planner/ before comparing the
selection with the highest-scoring accepted candidate and fixed baseline using the
task's evidence rules; cite tradeoffs, conflicting evidence and untested claims.
If rationale or supporting evidence is missing, identify the missing item without
claiming that no rationale exists.

Always return verdict, feedback and a JSON boolean goal_met at request.response_path.
For numeric-only goals use evaluator passed; for additional criteria inspect the
task and run history. Approve honest valid delivery even if goal_met=false.
Revise only for specific implementation/delivery defects with clear fixes.

At most one final implementation repair is available: the worker overwrites
the selected experiment's output, followed by fresh evaluation and result review.
On the second final review check the previous findings and regenerated delivery.
