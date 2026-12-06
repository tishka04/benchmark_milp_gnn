# Physical trajectories and the network dispatch baseline

## Matched trajectory intervention

A single primitive now modifies one physical device or service's trajectory
(e.g. a charge/discharge pair, reduction and payback, sustained directional
interzonal flow, or a commitment window). A group combines distinct such
primitives. Both arms score all 48 plans in their bank, including group
constituents, and the same number of support plans. The masked arm cannot
adopt grouped candidates. Both use the same local merit-order decoder.

The shared-state reachability audit considers 128 synthetic test profiles
(64 each from two independent portfolios), with no learning or benchmark
solver. At least one strictly complementary candidate exists on 24 days:
the candidate lowers cost by more than EUR 1 while neither constituent
alone improves cost, under the explicit candidate definitions. Groups beat
the best scored primitive on 20 days and improve its average cost by
EUR 124/day. With the additional restriction that a selected plan cannot
increase either emergency energy or reserve shortfall relative to the frozen
policy, groups still beat the best eligible primitive on 19 days. This is a
one-step diagnostic, not inference performance.

In the 64-day transfer pilot (two portfolios, two starts each), the local
merit rule costs 177,203 EUR/day; primitives alone 174,954 EUR/day; adding
groups 175,079 EUR/day. The conditional day-bootstrap interval for mixed
minus masked is [-338, 590] EUR/day, and each variant wins two of four paired
runs. There is evidence that physical complementarity exists in the candidate
bank, not evidence that the extra local gain transfers through this learner.

A minimal three-zone example verifies the mechanism: a 10 MW transfer on
either of two lines raises cost from EUR 4,800 to 5,000 or 7,000; putting
both lines on the same transit path reduces cost to EUR 4,100. An explicit
greedy path rule also finds this improvement without fitting; this mechanism
by itself is not evidence that neural learning is necessary.

## Stronger arithmetic baseline

The new network merit rule matches available ramp-constrained capacity to
higher-cost usage in another zone along one fixed path per O/D pair. It
then exchanges upward reserve over remaining line capacity with no resale.
There is no training, optimization solver or lookahead for flexible asset
scheduling. Battery and flexible demand stay neutral.

| Rule | EUR/day | Backup MWh/day | Reserve shortage MW-h/day |
|---|---:|---:|---:|
| Local merit | 179,809 | 58.78 | 17.75 |
| Network energy only | 164,855 | 38.48 | 28.92 |
| Network energy and reserve | 162,852 | 38.48 | 16.16 |

These are 128 synthetic days, four portfolios (32 days each, 2941, 4207,
7649, 8819). The joint rule improves the average cost by 9.43% and the
average shortfall relative to the local rule. With energy exchange alone
the reserve shortfall gets worse, despite the cost benefit. On the exact
32 days with an offline reference, the joint rule costs 168,942 EUR/day
versus the MILP at 139,704, roughly 20.9% above. This is a benchmark, not a
trained policy or a replacement for the solver.

Next question: can a learner add *intertemporal* flexibility (storage,
demand response and unit commitment) on top of a network rule that already
coordinates spatial exchanges and reserve? Separate its value from a
deterministic lookahead comparator and keep service metrics explicit.

## Reproducibility

Use `coupled_physical_pilot --seed 4207 --test 64 --audit` for the
reachability audit, repeat for 8819. Training uses seeds 4207 and 7649 with
default budget 48, 32 train/test days, two starts and one epoch.
For the arithmetic benchmark, run `coupled_network_merit --seeds 2941 4207 7649 8819`
with a new output directory. 44 unit tests passed.

