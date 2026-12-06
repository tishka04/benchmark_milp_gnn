# Full-day anticipatory benchmark

## Question and criterion

Does learning add value when the deterministic comparator can also use
the entire 24-hour load and renewable forecast? We require a lower
realized cost without increased reserve shortfall; we also keep
emergency supply separate to avoid just trading one service loss for
another. All schedules are verified with the independent arithmetic
checker. No optimizer or optimal schedule labels are used for either
training or inference. Existing MILP references are consulted offline.

## Same information, arithmetic prospective rule

A neutral spatial dispatch and shared-reserve pass produces an hourly
scarcity proxy. Over the whole forecast the rule schedules one paired
battery action per zone (taking efficiency, charge, and power bounds
into account) and one deferral plus recovery per zone. The order of
battery charging and discharging can reverse if initial energy allows
it; the demand recovery is always after deferral. It then screens
commitments using adjusted demand, can start the fast units one hour
earlier, recomputes feasible energy transfers, and shares reserve on
the remaining line capacity. The rule anticipates prices through the
proxy; it is not an LP, MILP or optimal day-ahead heuristic.

The exact same template family is available to the first neural
arm: 3 battery intensities x 3 deferral intensities x 2 advance-start
settings x 2 line-cap fractions = 36. A best fixed template is selected
only on the training data subject to average reserve and emergency use
not exceeding the original rule. This is not a constant schedule.
Each day still produces its own ramp-constrained commitment, transfer
and flexibility decisions from the full-day forecast.

The learned 64-random-feature model predicts relative cost, reserve and
backup for the templates, then selects one to execute, using decision
targets evaluated arithmetically on training scenarios. An independent
validation set sets the predicted margins. The all-template ceiling
evaluates all 36 only after the fact and chooses the best cost that is
no worse than the fixed rule in both service metrics on that day. It is
not the budget-matched method and is not an optimum outside this menu.

## Template selection results

Independent seeds 15521 and 23719: 80 train, 32 validation, 40 distinct
test days each. Both training sets select the template (1, 1, 1, .90).

| Policy | EUR/day | Reserve shortage MW-h/day | Emergency MWh/day |
|---|---:|---:|---:|
| Original network rule | 162,305.69 | 17.7946 | 38.1575 |
| Full-day deterministic rule | 151,238.96 | 10.7269 | 4.5099 |
| Learned guarded selector | 151,291.72 | 10.7311 | 4.3527 |
| Learned cost-only selector | 151,295.88 | 12.5081 | 4.3405 |
| After-the-fact service-preserving 36-template ceiling | 151,078.71 | 10.6743 | 3.6010 |

The full-day rule cuts cost 6.82% and reserve shortage 39.72% on these
80 days. Learning does not improve the rule in this menu; the guarded
selector adds 53 EUR/day (conditional paired-day bootstrap interval
8 to 104). It changes templates on only 12 days. Even using realized test
outcomes, the menu ceiling saves just 160 EUR/day (0.106%), so this result
does not by itself establish that a more expressive learner cannot win.

On the exact 32 days of the earlier independent MILP benchmark (seed
2941, not used to fit these selectors), the original network rule costs
168,941.74 EUR/day; the anticipatory rule, 158,416.64; and the MILP,
139,703.78 (mean bound 139,667.54). The deterministic relative gap falls
from 20.93% to 13.40%. The rule is still far from zero reserve shortfall
or emergency use (10.12 MW-h/day and 6.42 MWh/day on that subset).

## Direct residual outputs (separate fresh portfolios)

This arm is not restricted to the menu. It emits binary toggles and
signed continuous adjustments per asset and hour, centered on the
anchor's schedule controls. It can change commitment, dispatch,
battery, demand response and energy exchange controls. Reserve shares
are recomputed by the same arithmetic rule for both arms. Targets
are screened on five separate training neighbors and accepted only
when mean cost and training service guards improve or hold. Two
epochs; 36 scored source candidates per step. A separate set chooses
a checkpoint (including the frozen rule) without worsening mean
reserve or emergency. Test outcomes are not used in that choice.
Seeds 37111 and 40213 use 56 train, 24 validation and 40 test days each.

## Reproduction

Run `python -m research.decision_contracts.coupled_anticipatory --seed
15521 --out ...` (repeat seed 23719).
Run `python -m research.decision_contracts.coupled_anticipatory_residual
--seed 37111 --out ...` (repeat seed 40213).
Use `coupled_anticipatory_summary` with the paired run summaries.


### Direct output results

Both independent validation sets select the frozen rule (epoch 0).
On the 80 fresh test days, the unscreened final checkpoint averages
154,638.69 EUR/day against 153,552.51 for the rule: +1,086.18 EUR/day
(+0.71%; conditional paired day-bootstrap interval +728 to +1,451).
It lowers mean reserve shortage by 0.79 MW-h/day, but raises emergency
energy by 3.01 MWh/day. It improves cost without worsening either
service metric on 8 of 80 days. There were 44 accepted training updates
in 224 attempted steps. No accepted update changed the final tested
fast-unit commitment hours; most changes concern demand recovery and
battery trajectories. This experiment therefore rejects an advantage
for the tested transfer/update scheme, not all forms of direct learning
or the possible value of commitment changes.

48 tests passed. The main scientific implication is that rules with
equivalent scenario information substantially shift the comparison;
neither tested learned policy beats the strengthened deterministic
comparator on mean cost and both service metrics.
