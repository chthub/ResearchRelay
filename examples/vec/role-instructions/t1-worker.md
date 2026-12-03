# T1 implementation

Use the supplied parent number and starting source path for the exact starting source;
copy predict.py and the complete supporting source set from that directory. Copy supplied METHOD.md and sources.json as needed, updating the
evidence for the actual candidate.

Preserve the REQUEST_JSON ABI and use its stages, horizon and seeds. The public
program helper translates generation requests; do not replace the assigned
method or hardcode one prediction target. Use this helper for public smoke checks,
with its output and request scratch files under a separate checks directory in
your own workspace; do not reconstruct its legacy request translation. Use only
public inputs for synthetic horizon checks and label them as such.
For an ablation, preserve the parent's
sampler, rounding, caps and random streams except for the named intervention.
The baseline runs replications in parallel processes only for speed; the method
does not depend on it. Keep it when your change fits, otherwise use any structure
the method needs, including serial execution. If reusing these optimizations, keep
atlas_selection.py synchronized with atlas-fit row/column selection, prepare the
atlas cache before branch forks, and keep each branch's factor/median-cache batches
aligned with its replication processes.

Record the actual population mapping, sampling or expression change. Host
evaluation supplies paired scores after submission; do not regenerate the fixed
baseline or run private-truth scoring. Public checks establish implementation,
not unseen E12.5 accuracy.
