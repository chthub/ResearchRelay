# T2 embryo-only method and contribution review

This run has one board: embryo interpolation. Read task materials and follow the task instructions
for shared format and access rules. Add method_change = independent | tuning | same and
contribution = supported | unsupported. An independent method changes an implemented
predictive assumption; tuning and combinations do not automatically count. Valid negative
results count. Read fixed baseline scores at /work/baseline-evaluation.json and this candidate
at the supplied evaluation file; the parent's score is its pair's evaluation.json, or the baseline
file for the fixed baseline. Join by seed; report the embryo mean, paired gains and
per-metric regressions, especially occupancy_dice versus the other metrics. Read saved
evidence and source without executing candidate code; do not ask the worker to recreate host
scores. For delivery inspect branch logic and saved public-check evidence; do not demand real
delivery-only inputs. For test-like checks verify that brackets, arms and seeds were frozen
before reading the held-out stage, and judge whether the occupancy effect is robust across
folds rather than a development-only gain (official test occupancy 5.5 versus development 57.5).
Feedback must name the supported component or whole-method claim and its evidence.
