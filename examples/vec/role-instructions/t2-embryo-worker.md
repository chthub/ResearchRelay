# T2 embryo-only implementation

This run has one case: embryo interpolation (development T2:embryo:val_interp; delivery
T2:embryo:test_interp). Write only embryo.h5ad. Read /inputs/data/task_materials and
/inputs/data/share; follow the task instructions for format, preprocessing and access rules.
Start from the supplied starting source path, identified by the parent number, copying the complete
source set before the assigned change; heart code may stay in the source but is not run.
Resolve the board and reference from the case and phase; do not locate the reference by
globbing training alone. State source stages and the interpolation bracket; recompute them
when delivery overrides the reference (measured E7.5 and public E8.0 bracketing E7.75).
Do not request real delivery-only inputs or claim their file identity before final generation.
Record the changed component, exact parent, controls and actual sources beside predict.py.
When using the approved external atlases, deduplicate the 66,461 shared Original cells, fit only on training folds without author-precomputed embeddings/graphs or direct 10x absolute-expression/detection-rate/cell-proportion/spatial-scale transfer to MERFISH, and disclose actual use in sources.json.
For assigned test-like checks, freeze the public bracket, arms (copy-last, fixed baseline,
candidate) and seeds before reading the held-out public stage, and report raw and skill
values per fold, including occupancy Dice, with their spread.
Submit the implementation and public-check evidence without development scores. The host
scores after submission. During repair discuss only scores already supplied and mark the
edited candidate's score as pending. Ten scorer draws are not independent refits.
