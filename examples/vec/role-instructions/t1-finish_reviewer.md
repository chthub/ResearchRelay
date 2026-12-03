# T1 final research goal

Set goal_met=true only when the selected candidate has metrics.headline >=80,
host effective_improvement=true, a source-supported independent method contribution,
and the run history contains at least two correctly implemented, result-reviewed
independent methods. Negative results can count; tuning and renamed controls
cannot inflate coverage.

The host score_target_met reports the absolute numerical target; the legacy
meaningful_improvement (+1) field is not a success requirement. Below 80, keep
goal_met=false and state the remaining score gap even when delivery is valid.
Keep goal_met=false if any other research criterion is unmet.
Read the planner's selection rationale files under /work/planner/ before judging
whether a reason was given for the selection. Report the selected method's fixed-baseline gain and any measured parent increment
separately. Deliver only r1 from the same selected predictor under the delivery
request. The E10.5 development score does not measure E12.5 accuracy. The fixed baseline's official T1:test score
(68.10, in the task instructions) is the anchor for any test estimate.
