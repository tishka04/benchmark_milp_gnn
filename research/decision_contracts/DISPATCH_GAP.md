# Dispatch and interzonal gap audit

## Setup

This is a post-hoc diagnostic on the two archived 3-zone, 24-hour pilots
(seeds 1601 and 1877). There are 48 distinct held-out profiles, each evaluated
in two regimes, with three neural initializations per regime/profile. The
288 policy evaluations are paired; they are not 288 independent test days.
The audit reproduces all archived mixed-policy costs to 1e-6.

At evaluation only, compare the policy cost to a reference with (i) its
commitment and both energy/reserve line flows fixed, (ii) only its commitment
fixed, and (iii) nothing fixed. A separate islanded optimum fixes both sets
of line flows to zero and allows commitment to vary. The nested differences
are conditional on this order, not uniquely identified causal shares. All
MILPs in the audit are within a relative bound of 0.01%; small differences
between incumbent objectives (e.g. conditional vs unrestricted on the tight
grid) are below the certificate tolerance. They are treated as zero here.

Mean EUR per day, pooled with equal weight across the two portfolios:

| Regime | Learned | Reoptimize local quantities | Also reoptimize exchanges | Unrestricted MILP | Islanded MILP |
|---|---:|---:|---:|---:|---:|
| Loose | 279,521 | 141,750 | 99,023 | 98,439 | 141,768 |
| Tight | 383,869 | 152,185 | 131,646 | 131,647 | 152,205 |

Local reoptimization closes 76.1% (loose) or 91.9% (tight) of the policy gap.
Freeing exchanges then closes another 23.6% or 8.1%. Freeing commitment is
worth only 0.3% in the loose grid and nothing measurable in the tight grid.
The tight-grid neural and reference schedules keep all units on. The
emergency supply charge accounts for 97.7% of the net cost gap in the tight
grid, not a 97.7% causal attribution. Tight-grid line-energy transfers are
18.6 versus 740.1 MWh of gross absolute flow per day.

## Solver-free diagnostic

Use all available renewables up to usable local demand and dispatch the
single thermal plant in each zone towards residual load, clipped to its
feasible ramp and shutdown envelope. Keep commitment, energy flows, demand
response and battery trajectories fixed; reserve is recalculated by the
same arithmetic decoder, so it can change. This is a local merit-order-style
probe, not a full merit-order network dispatch and not new learned results.

| Regime | Learned | Local dispatch probe | Emergency before/after (MWh/day) | Reserve deficit before/after (MW-h/day) |
|---|---:|---:|---:|---:|
| Loose | 279,521 | 149,992 | 370.4 / 6.1 | 2.50 / 16.83 |
| Tight | 383,869 | 199,928 | 791.1 / 169.3 | 58.49 / 62.92 |

The probe improves all 288 evaluations. It closes 71.5% and 72.9%,
respectively, of the original gap to the unrestricted reference, but does
not improve reserve service. Merely prioritizing renewables, without
changing the thermal control, lowers tight-grid cost only to EUR 378,194.

## Reproduction

Run from the repository root:

```text
python -m research.decision_contracts.coupled_gap_audit --pilot research/decision_contracts/results/coupled_matched/summary.json --out research/decision_contracts/results/gap_matched
python -m research.decision_contracts.coupled_dispatch_probe --pilot research/decision_contracts/results/coupled_matched/summary.json --out research/decision_contracts/results/dispatch_matched
```

Repeat replacing matched with replication. The dispatch probe also accepts
`--mode frozen` to test the same arithmetic rule with the untrained original
policy controls.


## Same dispatch rule without training

Applying the probe to the frozen, untrained control policy yields EUR
149,970 (loose) and EUR 199,912 (tight), versus EUR 149,992 and EUR 199,928
with trained controls. Thus the arithmetic benchmark nearly erases the
observed benefit of training in this head replacement test; it is slightly
cheaper untrained in the pooled averages. This does not invalidate the
original matched grouped-vs-masked ablation, which used a different dispatch
head. It does mean that ablation does not establish an advantage over a
credible simple physical baseline. It also does not tell us what training
would learn *with* the new dispatch parameterization.

Next experiment: center thermal outputs around a ramp-feasible residual-load
schedule, let the network emit deviations (with no optimization-based
repair), and repeat the masked-vs-grouped test against the same frozen
baseline at matched budgets. Use cases with multiple units per zone and
nontrivial commitment, and report cost and reserve service separately.
