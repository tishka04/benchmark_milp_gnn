# Residual learning on top of a local merit order

## Question

Can a solver-free policy improve on an arithmetic dispatch baseline, and do
explicit grouped moves add anything once the decoder already coordinates
local power with storage and demand shifting?

## Model and test

- 3 zones, 24 hours, 2 thermal units per zone (one slow and cheap, one
  responsive and expensive), network capacity shared between energy and
  reserve, terminal battery state and 100% within-zone demand recovery.
- The untrained policy runs the slow unit and starts the peaker if a fast
  load-and-reserve screen requires it, including a one-hour lead. Renewable
  output is prioritized, dispatch honors physical ramp envelopes, reserve is
  allocated up to local headroom. It schedules no battery, demand response
  or exchanges in the neutral state.
- The trained network outputs binary toggles to that commitment screen
  and signed deviations from local merit-order dispatch and neutral reserve,
  plus storage, demand response and interzonal controls. Bounded arithmetic
  guarantees the modeled equalities (including terminal state); emergency supply
  and reserve shortfall remain allowed explicit variables.
- The two learning arms use the same generator, group constituents are
  included among the single-coordinate candidates, and both arms score
  exactly the same number of proposals and train-only support scenarios.
  The masked arm cannot adopt a group proposal. Once the policies diverge,
  their realized proposal pools need not be identical.
- Two original portfolios (2941 and 7261): 24 train days, 32 held-out days,
  two initializations, one epoch, 32 candidate scores/step. Replications
  (4207 and 7649): 40 train days, 32 held-out days, two initializations,
  two epochs, 48 candidates/step.
- No solver or labels at training or inference. Separate offline MILP for
  benchmarking only. Bootstrap intervals, when shown, are conditional
  on the trained policies and portfolios, resampling distinct held-out days.

## Mechanism check

In the small ramp example, the neutral rule uses 10 MWh of emergency supply.
A residual battery charge the previous hour and its recovery at the peak
eliminate the emergency supply and return the battery to its starting state.
The decoder automatically dispatches more thermal power to meet the charging
load, so a separate thermal output edit is not necessary in this example.
This is a reason to compare actions at the physical-trajectory level rather
than equate one output coordinate with one physical decision.

## Reproduction

From the repository root, run `python -m research.decision_contracts.coupled_residual_pilot --seed 2941 --out research/decision_contracts/results/residual_2941`;
repeat for 7261. Add `--train 40 --epochs 2 --budget 48` for 4207 and 7649.
Use `coupled_residual_summary` with the resulting summary paths, and
`coupled_residual_reference` with a pilot summary for offline MILP evaluation.


## Results (128 distinct held-out days, four independent portfolios)

| Model | Cost (EUR/day) | Emergency supply (MWh/day) | Reserve deficit (MW-h/day) |
|---|---:|---:|---:|
| Untrained merit order | 178,188 | 57.26 | 17.50 |
| Single-coordinate corrections only | 176,508 | 50.95 | 18.46 |
| Single and grouped corrections | 177,003 | 51.76 | 18.43 |

Relative to the untrained rule, the single-only trained model saves EUR
1,680/day (0.94%; paired day-bootstrap 95% interval EUR 1,292 to 2,060)
and wins in all eight paired training runs. Mixed saves EUR 1,185/day
but costs EUR 495/day more than singles (conditional interval EUR 186 to
806), and is better in only one of eight training runs. Portfolio means
all favor singles. Both trained policies still increase reserve shortfall
slightly; neither is a strict cost-and-service improvement. Commitment
does not change on these held-out schedules. Mixed selected 71 grouped
moves in 416 updates attempted across portfolios, so its result is not
explained by never selecting groups.

The inference is limited to this model, group generators, and training
budgets. The decoder already propagates some single-coordinate edits
through several physical decisions. A more decisive next test measures
groups in physical schedule space and uses scenarios where a single
commitment move cannot stand in for the coordinated change. Report both
service and cost rather than just the scalar objective.

Verification: 40 unit tests passed, including neutral merit order,
the ramp/storage mechanism check, and randomized feasibility.

### Offline MILP, first portfolio only

For the 32 paired days of portfolio 2941, the MILP mean lower and upper
bounds are EUR 139,668 and 139,704 (worst relative gap 0.229%). The best
learned arm averages EUR 184,434, roughly 32.0% above the reference.
The MILP averages 559.4 MWh of gross energy transfers and 102.5 MWh of
battery charging per day, versus 6.3 and 5.1 MWh for the single-only
learned policy on the same days. It only uses 0.23 MWh/day of emergency
energy and leaves 0.16 MW-h/day of reserve shortfall. These differences
are descriptive, not estimates of the separate causal value of controls.
