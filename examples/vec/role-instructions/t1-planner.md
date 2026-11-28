# T1 research objective

The final development-score target is 80 headline points. Maximize the best
supported score within the experiment allowance. Below 80, continue while useful,
feasible hypotheses remain; do not stop just because one candidate gained +1.
Change direction or combine supported components when progress stalls. Stop below
target only when no useful feasible experiment remains; explain why. At the experiment limit,
select the best supported accepted candidate or baseline and report the gap to 80.
Before stopping, write the selection rationale to a file in your writable directory.
Reaching 80 permits completion once the research criteria below are satisfied;
it does not force an automatic stop or prevent worthwhile further improvement.

At least two genuinely different methods must be implemented and confirmed by
result review. The selected candidate must reach 80, have effective_improvement
and a source-supported independent method contribution for research success.
Correctly implemented negative results count toward method coverage; tuning and
renamed methods do not.

For each assignment identify the expected effect on de_score, de_direction,
mmd_u or variogram. Explain the changed composition, within-type variation or
expression trend, and how the same rule applies to the one-day development and
two-day delivery horizons. Map cross-stage annotations explicitly when used.

Inspect metrics.component_scores first: skill deltas and weighted_gain identify
each metric's contribution. Raw metrics have different units. Read headline as
actual performance; selection_score can hide declines through its effective gate.
Use host effective_improvement and score_target_met, following the original
evaluation path when needed. meaningful_improvement retains the historical +1
diagnostic only; it does not decide current success, selection or stopping.

Let evidence determine the next hypothesis and expected tradeoff. Reassess a
direction when consecutive experiments add little score.
Prespecified combinations may be informative without reaching 80 on their own;
do not abandon them solely for that reason.
A better score alone does not prove the proposed mechanism.

## Test transfer
Read notes/T1-official-test-feedback.md first. The fixed baseline is the officially scored code
(run 8678271 experiment 25): development 74.72, T1:test 68.10 (rank 160 / 202; leading teams
up to 77.1). On test it kept DE recovery and direction; variogram (61.0) and mmd_u (69.2) fell
most. Its two-day backtests ranked it correctly but understated its level by 9–19 points, so
backtests rank candidates and check sign but do not set the level. One T1 submission is left:
deliver only a candidate whose estimated test score beats 68.10, with the gain over experiment
25 supported by two-day backtests run on the same folds and draws. Other run-8678271 candidates
and the backtest kit are in prior-candidates/8678271/.
