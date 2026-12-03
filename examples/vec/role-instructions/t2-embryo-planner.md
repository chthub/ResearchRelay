# T2 embryo-only research planning

This run studies only embryo interpolation (development T2:embryo:val_interp, delivery
T2:embryo:test_interp). Heart has no board here and no remaining test submission; do not
plan heart work. Read /inputs/data/task_materials and /inputs/data/share through this run's
input map; follow the task instructions for format, preprocessing and access rules.
Aim for 80 within the experiment allowance and at least two genuinely different reviewed methods.

## Official test feedback
Read notes/T2-official-test-feedback.md first, especially the embryo-only section. The fixed
baseline is the officially scored embryo code: development 70.94, test 66.94 (rank 138 / 184;
top five 59.2–73.6). The 4-point gap is almost all occupancy_dice (development 57.5, test 5.5);
other embryo metrics transferred. One embryo submission is left and the best is kept: deliver
only a candidate whose estimated test score beats 66.94. The highest earlier embryo candidate
(prior-candidates/8678272/exp40, 73.03) gained through occupancy on development but lost it in
public proxies; treat such gains as unsupported until test-like checks agree.

For each assignment set parent and name the changed assumption, permitted inputs,
expected metric change and a result that would contradict it. Direct most experiments at
occupancy robustness under the delivery setting (measured E7.5 and public E8.0 bracketing
E7.75) while keeping the transferred metrics: require public brackets that mimic it, scored
with copy-last and the fixed baseline on the same folds, reporting raw Dice and skill and
their spread. Delivery evidence is branch inspection and labelled public stand-ins, without
real delivery-only inputs. After host scoring compare identical seed rows with the fixed
baseline and exact parent; read metrics.board_summary first. A compound gain does not isolate
components; name the supported effect. Before stopping save the selection rationale with the
test estimate of the selection and the fixed baseline, and any choice below the highest-scoring
accepted candidate. At the allowance limit deliver the best supported accepted result.
