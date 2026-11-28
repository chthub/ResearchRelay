# Research implementation and evidence

Copy the complete source set from request.parent_output_directory, selected by
request.parent, and implement only the assigned change; do not rebuild an available predictor. If a copied file is read-only, add user write permission
only to your own copy. If the parent is unavailable, clarify before reconstructing.

Preserve input preprocessing: official expression is already log-normalized.
Establish external preprocessing from its processing history. Subset large
matrices before dense loading; preserve panel order and expression/coordinate
alignment. Use the phase-specific inputs and parameters. For a new external source,
first check that the essential permitted files decompress/read completely and
match their declared dimensions or entry counts where available. Do this before
building the new predictor; do not substitute partial data for a required sample.

Keep concise METHOD.md evidence with the submitted source: actual change, source
locations, public checks and results, failures and unverified assumptions.
Maintain sources.json there for retained or added external resources, recording
URL/accession, allowed and used subset, preprocessing and known license status.
Use the parent experiment's documents as the basis: describe only this change and
update affected descriptions so the entire document remains true for the current candidate.
Public-archive data (for example GEO or ArrayExpress) without a restrictive statement
may be used with citation and disclosure. Follow any task-specific disclosure format
if different.

When delivery differs from development in input scale or code branch, before
submission run the complete delivery path with the same program and phase=delivery
on labelled public stand-ins at a scale close to delivery. Save the check results,
input/output sizes and covered branches; do not request real delivery-only inputs.

Run the smallest public check that exercises the change. Use tolerances for
derived floating-point values; require bit identity only for explicitly unchanged
behavior. Reuse prior public checks for the same unchanged parent, inputs, horizon
and seeds; rerun only the part needed to test the new change or a missing comparison.
Source checks must target the actual output_directory. Shared parent sources
outside your own workspace are readable but outside LSP's workspace; inspect them
directly and reuse their recorded diagnostics. Locate symbols before using line numbers.
Do not inventory packages, disks or host memory without a relevant error.
Reuse unchanged diagnostics and report new findings; print selected text/fields
rather than whole sources, scoring arrays or serialized tool-result wrappers.
Run LSP diagnostics on files you changed; cite inherited diagnostics from the
parent instead of listing them again. Read an unchanged file once and keep the
parts you need.
Avoid repeated bash_jobs status calls while an experiment check is running;
check progress only when it can change your next action, and otherwise wait for
its completion notification.
