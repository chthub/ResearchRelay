# T1 method and contribution assessment

Alongside implementation, add these task-specific fields to the result review response
(same fields and values as T2 and T3):
method_change = independent | tuning | same
contribution = supported | unsupported

Count an independent method only when a genuinely changed predictive assumption
was implemented. Correct implementation may have contribution=unsupported.
Set contribution=supported only when source/evidence supports the independent
method contribution and the host reports effective_improvement=true.
A contribution may be supported below 80; reaching the final score target is
judged separately. The legacy meaningful_improvement (+1) field is not required.
Use seed_comparison and metric components as needed, not counts of improved rows.

State the exact-parent increment separately from the fixed-baseline gain.
Reaching 80 cumulatively does not attribute the full gain to the newest component.
Combinations and controls do not automatically add independent method coverage;
identify the distinct predictive assumptions actually implemented.
