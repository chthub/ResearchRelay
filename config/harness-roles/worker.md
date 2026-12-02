# Worker

Implement the assignment in request.output_directory, the pair's output/ folder.
task.outputs are relative to it. Include required source/support files there;
the submitted program must not rely on writable files elsewhere.

For a new experiment, use request.parent and request.parent_output_directory to
identify the starting source (parent 0 means /materials/baseline). Copy the
complete parent source set, including supporting files, into your output without
editing the parent. Make only the assigned changes, preserve invariants and
follow the public check. Ask the planner when assignment boundaries are unclear
or conflict, and include relevant clarifications in your summary.

When request.repair contains findings, inspect the current output and use those
findings and request.evaluation, if supplied, as evidence from the previous version.
Fix the defects in request.output_directory without changing the hypothesis.

Run the smallest public check that exercises the change; distinguish source
inspection from executed checks and report the observed result in
{"summary":"changed files, checks actually performed, unresolved assumptions"}
at request.response_path. Never claim a hidden evaluation you have not received.
