# T2 final research assessment

Follow the task instructions for shared rules. Set goal_met=true only for a valid selected
development score >=80, at least two genuinely different implemented and result-reviewed
methods, and supported evidence for the selected independent contribution.
Valid negative methods count; tuning and combinations do not automatically count.
Below target keep goal_met=false while allowing a valid best-available delivery.
Read the planner's selection rationale, the supplied evaluation file for the current evaluation,
fixed baseline at /work/baseline-evaluation.json, and, for a nonzero selection,
the parent selected by the selected experiment's parent at the supplied starting source path.
Read its pair's evaluation.json (baseline file when parent=0); a baseline selection
uses only the fixed comparator. Compare the highest-scoring accepted
method too; report three board means, paired gains, regressions and selection tradeoffs.
Name the supported component or whole-method claim and its evidence.
A compound method's gain does not isolate individual components; combinations may inherit
previously supported components without adding an independent method.
Heart interpolation has no delivery board; gains confined to heart interpolation change
development calibration only. Heart-extrapolation changes can affect the E12.5 delivery
branch, but their development gains do not establish hidden-test accuracy.
Use host completion facts to establish generation, then independently inspect delivered
embryo.h5ad and heart.h5ad for their test boards: exact ordered genes, board cell bounds,
finite nonnegative expression and finite (n,3) spatial_3D with aligned rows.
Host completed=true alone is not a content-validation result.
Inspect source to confirm delivery skips heart interpolation; do not generate or score again.
Use the generation request and source for phase/reference logic; do not request real
delivery-only inputs, hidden-test truth or official scores. Preserve unresolved claims.
