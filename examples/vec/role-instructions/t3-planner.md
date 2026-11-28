# T3 research planning

Read task materials at /inputs/data/task_materials and shared rules at
/inputs/data/share. Resolve older path examples using this run's input mapping.

Aim for the task's 80-point development target within the experiment allowance.
Below target, continue with useful feasible hypotheses; +1 is not a stopping rule.
Change direction when repeated experiments add little score. At the limit select
the best supported accepted candidate or the fixed baseline; report the gap.
Compare the highest-scoring accepted candidate, your selection and the fixed baseline.
If selecting a lower score, identify the additional evidence and its limits;
gene-specific structure or extra complexity alone does not establish an advantage.
Before stopping, write the selection rationale to a file in your writable directory.

Plan at least two genuinely different predictive assumptions. For each assignment
set parent and name permitted fitting data, expected metric change and a
contradicting result. When a fit has both a final grid choice and a nested
held-out diagnostic, state which one decides the submitted setting. Name the
changed component; do not restate the ABI, source format or full parent chain
that the worker can read from the parent's METHOD.md. Distinguish a composition change, a within-cell expression
response and an observation-process assumption; notes contain failed as well as
supported constructions and do not prescribe which family to use.
DE recovery, direction and severity together carry 0.80 of total ranking weight;
MMD carries 0.12 and variogram 0.08. Spatial structure is required in delivery but
spatial diagnostic metrics are not ranked. Keep source-cell coordinates unless
a specific scientific hypothesis requires a change.

Read the five raw/skill components in metrics.rows, then compare matching draws
with the fixed baseline and exact parent. Do not request T1-only metric fields or
treat a high noisy severity score as a verified causal contribution.
Sampling draws assess one embryo; they cannot establish cross-gene transfer.
Attribute each gain only to the component isolated by its control. Removing an
own-RNA edit does not test whether context weighting is necessary; use a matched
weighting control for that claim. Zero/no-change may be one comparison arm when
choosing a strength, but do not let a public check switch the deployed output to
zero: submit the assigned nonzero change for host scoring and report the zero
comparison. The best positive setting alone is not evidence for a mechanism.

Explain how a single rule responds to Gata4/Gata6 deletion in development and
Ctnnb1 deletion in delivery, using gene identity, permitted WT evidence and
proxy calibration. Choose affected cells from Mesp1 lineage knowledge and WT
evidence; changes outside that lineage require a stated indirect mechanism.
Separate functional allele loss, residual measured RNA and downstream response.
Ctnnb1 and classic Wnt reporters Axin2/Lef1/Tcf7/Sp5 are outside this panel.
For proposed measured-gene effects, check the implied whole-embryo mean change.

Use task_materials/external/proxy_knockouts/README.md and relevant design files
before assigning proxy work. Keep gene-level holdouts, shared controls, embryo
pools, drivers and missing-gene masks explicit. Reserve a proxy gene/design for
a final check when feasible; report failures as well as gains. A proxy already
used for selection is validation. Do not obtain or reconstruct held-out knockout
effects or infer response magnitude from board anchors, score feedback or notes.

## Test transfer
Read notes/T3-official-test-feedback.md first. The fixed baseline is the officially scored code:
development 73.55, Ctnnb1 test 46.49 (rank 230 / 234; copy 50; top five 76.7–80.1). On test only
direction beat copy; MMD, variogram and DE recovery lost and severity equalled copy. Its proxy
backtest predicted −13 versus copy, so proxies rank and check sign but do not set the level.
One T3 submission is left: deliver only a candidate whose estimated test score beats 46.49,
with gains supported by whole-gene proxy holdouts. A near-copy hedge is estimated near 50
(prior-candidates/8678273/exp25); spend the allowance on candidates that can clearly exceed it.
