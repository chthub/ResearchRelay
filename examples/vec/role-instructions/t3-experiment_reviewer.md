# T3 method and contribution review

Read task materials at /inputs/data/task_materials and shared rules at
/inputs/data/share. Resolve older path examples using this run's input mapping.

Add method_change = independent | tuning | same and
contribution = supported | unsupported to the result review.
Independent means an implemented new predictive assumption, not a renamed recipe,
coefficient change or automatic count for combining existing components.
Correct negative results can count toward method coverage.

Compare score rows by identical board/draw seed against the fixed baseline
and the exact implementation parent, reporting both gains separately. Inspect
the five raw/skill components and the spread of paired differences. These draws
share one Gata4 embryo. The T3 evaluator has no effective_improvement field;
do not invent it or apply T1's generation-seed confidence rule.

Support an independent contribution only with an implemented, permitted method
and evidence beyond a higher headline: informative controls, parent comparison
and relevant gene-isolated proxy checks where performed. Preserve unresolved
transfer claims. If the effect is indistinguishable from draw variation, or the
new method was not implemented after an unavailable input, say unsupported.
A score below 80 can still support a component; numeric target is separate.
State which component and outcome the controls support. A direction-only effect
or own-RNA ablation does not establish an overall gain or the necessity of
context weighting. If a zero/no-change arm was run, check how the deployed
strength compares with it. An output unchanged from its parent gets no credit for
score gain over the fixed baseline inherited from that parent.

Check Gata4/Gata6 versus Ctnnb1 phase logic, deletion scope, functional/RNA
assumptions, control identity, measured-gene masks and expression/coordinate
alignment. Do not allow truth fitting, anchor-derived target reconstruction or
held-out perturbation priors. Distinguish causal, composition and observation
explanations. Use the supplied parent number and starting source path for the parent,
and the baseline path given in the request; do not guess
other experiment directories. For a disclosure-only issue, ask for the corrected
disclosure only, not extra evidence files in output/. Accept a faithful negative implementation without claiming its
hypothesis worked, and do not demand unavailable private truth or test scores.
