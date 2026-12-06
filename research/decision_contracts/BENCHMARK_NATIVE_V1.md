# Native benchmark pilot

This is a new graph-temporal model with fresh weights, not a fine-tune of the fixed-size V6 tensors. It retains the solver-free decoder and native-cost contracts idea. A single shared graph model reads the whole original day. The tested transport formulation is radial. All native assets are represented; hard decisions and recurrences are constructed by the decoder. Native power flows are computed by a tree pass; slack is counted separately as unserved energy. The decoder only represents a subset of feasible native plans (e.g. demand deferral per slot is capped by its ramp and routed using the given tree orientation), so the check is feasibility, not a claim that the full original feasible set is parameterized.

The split uses salted hashes of unique scenario IDs: 64 training, 8 validation and 8 test per low/medium/high stratum, with the previously examined low case deliberately reserved as a probe in test. We did not fit any MILP or LP outputs. Training proposes exact hard plans, computes the native objective arithmetically, and distills the best sampled edits. The zero-head baseline matches the original idle-flex arithmetic adapter on the probe. The stronger rule previews electrical deficits and evaluates a few hard thermal dispatch proposals by native cost, with no neural network. A separate residual network starts from the strongest rule's schedule. Checkpoints were chosen by the mean of the three median validation improvements normalized by a scenario-native demand/price scale; test references are not used in that objective.

From the repo root, on Windows:

```powershell
$py='.venv/Scripts/python.exe'
$m='research.decision_contracts.benchmark_native_train'
$r='research/decision_contracts/results'
& $py -m $m smoke --out "$r/native_v1"
& $py -m $m train --out "$r/native_v1" --epochs 12 --attempts 12
& $py -m $m train --guided --out "$r/native_guided_v1" --epochs 8 --attempts 10
& $py -m $m train --residual --out "$r/native_residual_v1" --epochs 6 --attempts 9
& $py -m $m reference --out "$r/native_v1" --limit 25
foreach ($run in 'native_v1','native_guided_v1','native_residual_v1') {
  & $py -m $m evaluate --out "$r/$run" --ref-dir "$r/native_v1"
  & $py -m research.decision_contracts.benchmark_native_summary "$r/$run/evaluation.json" "$r/native_v1" --out "$r/$run/summary.json"
}
```

The Pyomo audit loads plans without optimizing, verifies all constraints/domains and cross-checks the native objective. Relative regret is divided by the absolute net objective, including export revenue. Large ratios on net objectives near zero should be read alongside the absolute euros and physical unserved MWh. "Gap to incumbent" is not a certified gap on timed-out cases; the individual MIP bounds and status are also recorded. High criticality denotes the existing benchmark stratum, not the former small-grid synthetic stress cases.


## Held-out result (2026-12-03)

Residual epoch 4 beat the stronger arithmetic rule in native net cost on 8/8 medium and 8/8 high cases (paired medians -EUR 2.87m and -EUR 5.81m). It beat cost without increasing unserved MWh on only 4/8 and 2/8, respectively. On the high stratum, median unserved energy was 20.22 versus 19.40 MWh and both served all demand on only 2/8. Thermal generation fell by a paired median 23.79 GWh in high, with unchanged total commitment-hours on all 8. This does not imply identical binary schedules. All 24 learned schedules pass the native feasibility check; the unserved variable is legal in the native formulation.

Median relative regrets, residual vs rule: low 6.73% vs 5.45%, medium 51.92% vs 54.88%, high 178.62% vs 194.82% to the time-limited incumbent. High regret must not be interpreted as a certified optimality gap. The original 4-zone probe moved from 11.62% frozen V6 transfer to 5.75% for the plain retrain, still worse than 2.47% for the arithmetic rule. The residual checkpoint recorded 7.08% on that probe. The evidence supports a cost gain beyond the strong rule for medium/high, but not a service-preserving gain or the 5% goal.


## 2026-12-03: Native service-preserving contract ranker

`benchmark_native_service.py` learns to rank local 4h/8h/full-day edits using only the arithmetic decoder. 35,717 candidate labels (16,392 profitable without additional total unserved energy) from the 192 original training cases. No MILP reference files, solver labels or optimization calls in fitting or inference. Use the 60 formerly unused native scenarios (20 per stratum); high cases have 88–164 zones. The heuristic and learned policies are anchored on the same initial arithmetic dispatch, use the same edit family and do 3 rounds of 12 exact cost/energy evaluations. Each trial is accepted only if it reduces net cost without increasing unserved MWh. An additional strict policy enforces that check at every zone-hour, not just at system level.

Under the pointwise service gate, learned ordering beats the hand-built ordering on low 16/20, medium 14/20, high 18/20. Median paired savings EUR 51,188, 80,888, and 564,332, respectively. On the high cases, the network loses one and ties one; the median amount unserved is 8.83 MWh for both, and the learned plan never increases unserved at any zone-hour relative to the anchor. Frozen residual with a one-decode service check improves the anchor on only 5/20 high cases and is not a matched-budget control. Exploratory 12 vs 36 evaluation: learned K=4 three rounds vs heuristic K=12 three rounds wins 16/20 high while retaining the same high median paired saving. None of these comparisons establishes distance to MILP.

```powershell
$a='research/decision_contracts/results'
.venv/Scripts/python.exe -u -m research.decision_contracts.benchmark_native_service --out "$a/native_service_v1" --frozen "$a/native_residual_v1/checkpoint.pt" --audit
```

Files: `results/native_service_v1/{checkpoint.pt,evaluation.json,budget_12_vs_36.json}`. The latter compares `run_rank(c,m,"net_point",k=4,rounds=3)` with `run_rank(c,m,"rule_point",k=12,rounds=3)` on the same 60 unused instances. Timing excludes initial anchor, JIT compilation and any offline auditing and depends on host load.


## 2026-12-03: Offline benchmark against MILP on the ranker's untouched 60 cases

The fixed strict-service ranker predictions were taken from the already saved evaluation, not recomputed or retrained using any MILP result. Baseline is the native Pyomo formulation, cold HiGHS, one solver thread and 30 s time limit per instance, requested relative tolerance 0.01%. Benchmark compares the original native objective including export revenues; regret ratios divide by the absolute incumbent objective. Critical MILP runs may be time-limited, so use the paired absolute bounds from feasible incumbents and dual bounds to bracket true regret. Separate the cost of involuntary energy not served from other net costs.

```powershell
$a='research/decision_contracts/results'
.venv/Scripts/python.exe -u -m research.decision_contracts.benchmark_native_service_milp --eval "$a/native_service_v1/evaluation.json" --out "$a/native_service_milp30" --limit 30 --jobs 6
.venv/Scripts/python.exe -u -m research.decision_contracts.benchmark_native_service_paired "$a/native_service_v1/evaluation.json" "$a/native_service_milp30"
```

Results: paired median regret to the HiGHS incumbent was 4.33% low (+EUR 1.09m), 62.23% medium (+EUR 18.96m), and 126.57% high (+EUR 41.99m). Overall median relative regret was 59.74%; 11/60 lie within 5%, all in low. HiGHS reported optimal termination on 19/20 low, 6/20 medium, and 0/20 high. The true median absolute regret on high lies between EUR 41.99m and 55.60m given the available bounds. High median unserved energy was 8.83 MWh (ranker) versus 1,123.99 MWh (time-limited incumbents). High paired median extra net cost excluding the involuntary shedding penalty was EUR 52.68m. Raw readout: results/native_service_milp30/{summary.json,paired_comparison.csv}.

### Fixed-binary audit and solver-free thermal trim

All 20 high cases: LP at fixed native binaries and no additional unserved in any zone-hour saves EUR 30.82m median and closes 75.7% (case-paired median) of regret to the 30s MILP incumbents. Remaining paired median gap EUR 8.85m vs incumbent, up to EUR 21.99m vs the available lower bounds. Main paired median savings: fuel EUR 18.04m and overgeneration-spill penalty EUR 14.11m; component medians do not sum to the median total. All 20 primary LPs and all 20 thermal-fixed, other-mode-relaxed LPs solved. The LP is a diagnostic only, never a deployment component or training label.

An additional solver-free implementation uses six grouped reductions in thermal power targeted at excess generation. It preserves actual thermal on/off and never raises ENS at a zone-hour; it saves EUR 17.42m median on 20/20 and closes 41.2% of the paired gap (median of per-case fractions). Relative median regret to the 30s incumbents moves from 126.57% to 73.82%. This is an exploratory evaluation on the already observed high stratum, not an external validation. See results/native_dispatch_audit_v1/{summary.json,thermal_trim.json,thermal_trim_gap.json}.

### Coordinated redispatch on a separate critical cohort

`benchmark_native_coordinate_cohort.py` reserves 24 scenarios by UUID hash, out of the top decile of fixed-scale criticality among 1,813 native cases of 88–164 zones not in the 300 existing criticality sets. The absolute threshold is 0.45508 (top decile within this fresh candidate pool), not the old high-set 25th percentile 0.480875. No solver results were used to select scenarios, train, or decide. Relative to the frozen ranker, the original thermal trim saves EUR 6.34m median on this newer cohort. Two matched-budget sweeps then modify generation, spill and flows along zero-, one- or two-edge paths, preserving all native binaries relative to the trimmed anchor and never increasing unserved power at any zone-hour. Original model objective and constraints independently checked on the neural-arm plan on all 24 cases.

At matched two-sweep budgets, interzone redispatch alone beats the same local-only rule on 24/24 cases by EUR 3.81m paired median and saves EUR 3.90m beyond the original thermal trim. The 48-scenario learned selector chooses two recipes from 12 based on arithmetic rollout targets; vs the best two fixed recipes by training mean, it wins 18/24, ties 3, loses 3, with only EUR 5.42k paired median extra savings. The contribution from spatial redispatch is robust in this transfer test; recipe selection adds a small increment and is not the main mechanism. Some involuntary unserved energy remains (median 2,507.84 MWh in this cohort).

```powershell
$a='research/decision_contracts/results'
.venv/Scripts/python.exe -u -m research.decision_contracts.benchmark_native_coordinate_cohort --out "$a/native_coordinate_v1" --refs --jobs 5
.venv/Scripts/python.exe -u -m research.decision_contracts.benchmark_native_coordinate --out "$a/native_coordinate_v1" --checkpoint "$a/native_service_v1/checkpoint.pt"
.venv/Scripts/python.exe -u -m research.decision_contracts.benchmark_native_coordinate_summary "$a/native_coordinate_v1"
```

The follow-up reachability audit keeps the final dispatch and searches all radial paths with residual directional capacity at each shortage hour. 97.44% of remaining unserved MWh has no instantaneous candidate among online ramp-feasible thermal/nuclear headroom, existing overgeneration, and recoverable curtailed wind/solar. Only 2.56% is at deficits with any such candidate available solely beyond two links. This is a local headroom diagnostic, not infeasibility: it excludes storage re-timing, changing imports, new commitments, and more complex coupled ramp changes. See results/native_coordinate_v1/reachability.json.

HiGHS references were computed independently at 30 s on all 24 cases (1 optimal termination). Median relative regret to incumbent on that same cohort: frozen ranker 149.02%, trim 134.06%, local repair 126.03%, fixed inter-zone sweeps 117.43%, neural recipe selection 117.30%. No schedule reaches 5%. Median native unserved energy is 2,507.84 MWh for the final model vs 167.49 MWh for the HiGHS incumbents. Paired absolute median gap to the true optimum is bracketed between EUR 36.44m and EUR 42.43m using the available bounds. Files: results/native_coordinate_v1/{cohort.json,coordinate.pt,evaluation.json,paired.json,reachability.json,refs30/}.

### Four-metric iteration protocol (2026-12-03)

Use the fixed two-recipe interzone plan as the control for the first storage
anticipation experiment; the previous 24 cases are development/diagnostic,
not an untouched validation set. Pick the next independent validation cohort
before running any variants. Freeze code and recipe before scoring on it.
Report case-paired median and upper-tail cost and ENS, as well as Pareto wins
and service failures; show absolute euro deltas independently of regret ratios.
Measure cold-start and warm wall-clock time end to end (loading and packing,
model/decode, and redispatch), on the same host with the same resources. Report
external audit and MILP comparison time separately. For CO2 use the existing
territorial convention in research/paper1_weights/protocol.json:
0.72 tCO2/MWh of native thermal generation, reported also per MWh served.
Record imported and exported MWh separately and do not call territorial CO2
a total footprint: the emissions of imports are not known in this protocol.
Exclude MILP labels and solver calls from training and inference.

The native source of the same emission factor is
`src.milp.defaults.THERMAL.emission_rate_t_per_mwh`; use that constant in
code. The loader already includes carbon price times that factor in thermal
marginal cost, so do not add carbon cost again to the native objective.
Track battery/pumped-storage throughput separately. If extra imports accompany
lower direct CO2 and exports are unchanged, report the break-even external
import intensity (direct tonnes saved / extra imported MWh), not an assumed
net emissions benefit. Border prices are constant and symmetric in each
scenario; separate storage gains from congestion/time-shifting from any
apparent price arbitrage.

### Anticipating shortage with batteries and pumped storage

`benchmark_native_storage.py` starts with the fixed two-recipe interzone
redispatch, then couples one earlier spill-to-storage injection with one
later storage-to-unserved delivery. Each route is at most two edges, with
directional residual capacity recomputed after each move. Real battery
round-trip efficiency and per-step retention determine how much is delivered.
Both legs preserve nodal balances; intermediate SOC has headroom, terminal
SOC is unchanged, and no existing shedding is worsened. Charge/discharge
flags may be switched only in the switch arm, without simultaneous charging
and discharging. Thermal commitment, thermal generation, DR and border
trades are untouched. This cannot cut territorial CO2 in absolute tonnes
by construction, although a higher served demand lowers intensity.
A later iteration can offer the same stored electricity to replace ramp-feasible
thermal generation, explicitly comparing cost/ENS/carbon gains and runtime.

`results/native_storage_v1/cohort.json` freezes 24 new critical test cases,
excluding the prior 24 development cases and the existing 300 benchmark
cases; the criticality cutoff remains 0.45508. Use the dev cases to choose
the lower mean native-cost arm with no zone-hour ENS increase, and freeze
that choice in `frozen_variant.json` before opening the new outputs.
`benchmark_native_storage_summary.py` separates ENS penalty from native
cost and measures fresh-process timings without external feasibility audit.

Storage V1 result: the fixed-mode experiment did nothing on 24 development
cases; allowing storage mode changes improved service in all 24 development
cases (paired medians -419 MWh, -EUR 3.41m). Freeze switch mode before validating.
On 24 disjoint critical test cases, 21 improve and three tie on ENS, with no
zone-hour worsening. Paired medians: -210.74 MWh and -EUR 1.689m native net
cost, but +EUR 33.9k excluding involuntary unserved penalties. ENS p90 moves
8,400 to 7,727 MWh. Direct CO2 and both border flows are identical case by
case. CO2 intensity per served MWh drops because service increases. Median
warm end-to-end latency moves 122.50 to 123.36 ms (paired increment 0.57 ms).
All audited original constraints pass (largest residual below 5e-13).

Reproduce using the frozen cohort and variant (files in
`results/native_storage_v1`):

```powershell
.venv/Scripts/python.exe -u -m research.decision_contracts.benchmark_native_storage --phase dev
.venv/Scripts/python.exe -u -m research.decision_contracts.benchmark_native_storage --phase test
.venv/Scripts/python.exe -u -m research.decision_contracts.benchmark_native_storage_summary test --cold 3
.venv/Scripts/python.exe -u -m research.decision_contracts.benchmark_native_coordinate_cohort --out research/decision_contracts/results/native_storage_v1 --refs --jobs 4
.venv/Scripts/python.exe -u -m research.decision_contracts.benchmark_native_storage_summary test
```

Cold/HiGHS chain launched after test (same command session), writes
`test_summary.json` and `refs30/`; check these first rather than relaunching.
Next experiment: start from the service-first storage plan, then allow
residual spill-to-storage moves to substitute ramp-feasible thermal dispatch
instead of another unmet load. Do not spend charge capacity before the service
pass, do not increase ENS at any zone-hour, keep terminal SOC, and require
improvement in native cost (excluding ENS is then a clean marginal comparison).
Measure territorial CO2 changes. Compare a one-recipe fast variant against the
two-recipe control at paired quality/latency; reserve another disjoint test cohort
before starting. No MILP plan enters candidate generation or scoring.

Storage V1 offline references are complete: 24/24 30-second incumbents,
2 optimal terminations. On this same cohort, median relative gap falls
from 251.10% to 240.00%; median absolute gap moves from EUR 39.73m to
EUR 37.43m (true absolute median gap between EUR 37.43m and EUR 38.95m).
Natural net objective denominators can be near zero. No test case reaches
the 5% cost target. Reference median ENS is 154.04 MWh vs 1,582.22 MWh
for the storage variant. Fresh-process OS wall clock (three same-case pairs)
is noisy (43 to 93 s, either order); it includes imports and JIT, and
does not establish a cold-speed difference. Do not compare it directly with
the 123 ms warmed end-to-end inference number.

### Storage-backed thermal displacement

`benchmark_native_carbon.py` tests a second residual storage pass after the
service-first pass. Captured surplus displaces online thermal output only up
to the exact two-sided ramp and committed minimum, never changes ENS, and
must lower native EUR on each accepted move. Same CO2 accounting and audit
as Storage V1. Compare both existing redispatch recipes, best-of-two vs
a single recipe selected on development only by zone-hour service, ENS
then net cost. A one-recipe arm is a timing ablation, not an accepted
operating policy if it worsens service. The storage holdout becomes
development; the carbon holdout is disjoint from both previous 24-case
cohorts and from the 300 established benchmark cases. Results and frozen
recipe are in `results/native_carbon_v1`.

A separate, not yet validated next lever is `benchmark_native_border.py`.
The native market connects at one root. The residual radial tree gives a
linear-time service redirection: propagate residual unmet demand up the
tree through directional line headroom, then allocate that demand down from
the root, first by cancelling planned exports (no new gross imports).
A separate arm may buy extra imports if reachability and value of lost load
justify it; its external emissions must remain explicitly unknown. Start
from audited storage/carbon output. The earlier instantaneous reachability
audit did not test this source, so do not transfer the 97.44% result to it.
Audit maximum nodal constraint residual and report residual service gain,
direct CO2, exports foregone and gross imports before promoting it.

`benchmark_native_coordinate_fast.py` times an exact alternative to
discarding a coordinate recipe. It caches the thermal and nuclear ramp
envelopes at each node-hour, refreshing only the changed endpoints after
a move and all envelopes when the hour changes. Its benchmark alternates
timing order, warms JIT first, and requires bit-identical objective, flows,
dispatch and move counts before claiming a speed increase. Can be combined
with storage without changing any decisions if equality is confirmed.

Carbon result: the frozen two-recipe arm with secondary thermal replacement
wins on 22/24 critical held-out scenarios (two ties) for net cost and direct
CO2, with no change in zone-hour ENS. Paired medians: -EUR 457,809 (also
excluding ENS), -2,164.29 tCO2, +2.34 ms warm end to end. Routes and SOC
pass the native audit (largest residual below 5e-13). The one-recipe arm
(recipe 8 frozen from dev) reaches the same paired median gains with no
zone-hour ENS deterioration on any held-out case and saves 24.66 ms vs the
old two-recipe service-only workflow. Compared with the new two-recipe
carbon arm, its median paired cost is identical; worst observed extra cost
is EUR 39,345. Both preserve market flows relative to their own starting
plan during the carbon pass. These are incremental algorithm comparisons,
not evidence of closing the large gap to MILP.
The speed-only exact benchmark and separate 30s HiGHS comparisons were
started sequentially after the carbon holdout evaluation. Check
`results/native_coordinate_speed/evaluation.json` and
`results/native_carbon_v1/refs30/`; run
`.venv/Scripts/python.exe -m research.decision_contracts.benchmark_native_carbon_refs`
after all references exist to produce `paired_refs.json`.

The exact speed benchmark is complete on the carbon cohort. Both recipes
give bit-identical dispatch, flows, objective and counters in all 24 cases.
Warm median time for the pair of redispatch recipes: 106.66 to 11.56 ms
(paired median saving 92.98 ms); median prefix-plus-redispatch on that run
333.69 to 209.15 ms. The host load varies, so compare only within this
paired run, not against the independent absolute times in carbon evaluation.
Keep the exact faster two-recipe implementation over dropping a recipe
when quality is the priority. Cold startup not benchmarked for this change.
The native border redirection remains the next unvalidated service lever.

Border follow-up CLI: run
`.venv/Scripts/python.exe -u -m research.decision_contracts.benchmark_native_border dev --limit 6`
for the preliminary audit, then full `dev` and `test` separately. The
readout has two predeclared arms: reduce exports only, and allow additional
imports when price is below VOLL. Neither can shift shedding between
zone-hours. Compare both without selecting on test. Uses the bitwise-verified
fast two-recipe redispatch; cold speed still not established.
A command chain already waits for all 24 carbon references before writing
`paired_refs.json` and running the six-case border smoke. Check outputs
before relaunching.

Carbon references completed (24/24 valid incumbents at 30 s, 5 optimal).
The two-recipe carbon pass lowers median regret to incumbent from
EUR 31.89m (153.52%) to EUR 31.40m (151.61%); the median absolute
true gap is bounded by EUR 31.40m to 37.48m. Zero cases meet 5%.
HiGHS median ENS 248.17 MWh, paired carbon arm excess ENS +829.80 MWh.
Its direct CO2 is much lower: paired excess of the carbon arm +56,137 t.
A useful follow-up is to audit the native incumbent mix (especially
imports/nuclear/hydro) before concluding that further storage edits
could close the bulk of the gap. These incumbents remain strictly
evaluation-only. See `results/native_carbon_v1/paired_refs.json`.

Border smoke completed: on the first six already observed carbon cases,
neither export redirection nor additional imports improved ENS (zero moves,
both audit clean), even though five have residual ENS. This is diagnostic only,
not an unseen validation. The border lever is low priority unless a broader
reachability audit shows unused capacity. On the 24 carbon-reference pairs,
median gross import difference is exactly zero and median gross export
difference (algorithm minus HiGHS) is -1,047 MWh: extra imports do not explain
the paired +56 kt territorial CO2 median gap on their own. Next wake:
decompose the gap using dispatch mix, or target local hydro/DR headroom.
For a decisive service experiment consider a multi-hour zero-sum DR change
behind each congested cut, keeping exact DR rebound and the zone-hour ENS
guard. Do not select or tune on the reserved border holdout.

### Reservoir hydro behind congestion

`benchmark_native_hydro.py` couples an incremental hydro release to a
same-hour service or ramp-feasible thermal sink over at most two edges.
Service is allocated before thermal replacement in the pass. The primary
arm converts hydro spill at the same hour or reallocates earlier/later
hydro spill to target release, preserving each reservoir's terminal level.
The drawdown arm additionally uses unused terminal storage when the native
formulation permits it (no reservoir terminal floor), reporting the extra
MWh of water explicitly. This is a sensitivity, not a free operational gain.
Both preserve thermal commitment, existing battery/DR schedules and pointwise
ENS. Use exact original model evaluation. Development smoke then fixed
test on 24 separately reserved cases; no tuning on the test. The next
comparison additionally stores physical energy by technology for both sides;
offline HiGHS is never used in inference or to choose moves.

```powershell
.venv/Scripts/python.exe -u -m research.decision_contracts.benchmark_native_hydro dev --limit 6
.venv/Scripts/python.exe -u -m research.decision_contracts.benchmark_native_hydro test
.venv/Scripts/python.exe -u -m research.decision_contracts.benchmark_native_coordinate_cohort --out research/decision_contracts/results/native_hydro_v1 --refs --jobs 4
.venv/Scripts/python.exe -u -m research.decision_contracts.benchmark_native_hydro_refs
```

The test and offline reference chains were already launched, in sequence.
Check `results/native_hydro_v1/` before re-running.

Hydro result on 24 unseen critical cases: all original constraints pass.
At identical per-reservoir terminal inventory: 14/24 direct CO2 wins,
paired median -EUR 6,040 and -18.93 tCO2, no ENS change, +0.45 ms warm.
Allowing more end-of-day drawdown: -EUR 101k and -540 tCO2 paired medians,
but -662 MWh median terminal stock and still no ENS change. This is not a
service breakthrough; do not promote the extra drawdown as a free gain.
Both variants' enrichment of the native goal is much smaller than the last
storage carbon result. Await offline comparison before diagnosing the
remaining mix gap.

`benchmark_native_dr.py` is the next service experiment. An early deferral
reduces local or reachable unmet load. The same MWh is recovered later
using only otherwise wasted low-carbon/surplus supply. Original tier
capacities, activation count, minimum activation, consecutive ramp and
zero final rebound are checked. Local-only vs up-to-two-edge paths tests
whether spatial cooperation matters. It uses the equal-terminal-water
hydro arm, not extra reservoir drawdown. It repurposes the unopened former
border holdout; its development set is the now-observed hydro test. A
six-case exact-audit smoke is chained after the hydro reference file.

Hydro reference mix diagnostic (same 24 pairs, offline HiGHS 30 s): the
equal-water arm is still +EUR 28.22m absolute median (79.17% relative;
2/24 within 5%; only 1 HiGHS optimal). Compared with the incumbent, paired
medians: +72.32 GWh thermal, -37.05 GWh wind, -13.79 GWh solar, +26.50 GWh
overgeneration spill, 0 nuclear and 0 gross imports. Medians are not
additive; patterns do not identify causality. More hydro output (+6.74
GWh) and lower ending water (-9.62 GWh) rule out lack of hydro generation
as the obvious aggregate bottleneck on this cohort. Informed the user of
the paired mix, not just another cost ratio.
A strong next generation-side candidate is a contiguous thermal reduction
with its ramp envelope, paid by available renewable/spill route headroom
at EVERY affected hour. A reduction at time t propagates left by the
observed downward-ramp slack, right by the upward-ramp slack; accept the
whole bundle if feasible, keeping commitments unchanged. Compare against
an equal-budget single-hour-only renewable redispatch control.

Prototype `benchmark_native_ramp_bundle.py` implements a first version of
the ramp-cone idea (not validated yet). It reduces thermal output around
a chosen hour and propagates only necessary cuts into adjacent hours
while keeping all binary values and ENS fixed. Each hour's reduction is
paid by renewable curtailment or unavoidable overgeneration from the same
source/sink pair, subject to residual line limits. The comparator accepts
a fixed budget of up to 64 single-hour moves over the identical candidates.
Call `apply(c,base,route,multi)` and audit exact feasibility on both arms
before reporting. More general source switching across hours is a follow-up
if the same-pair restriction is costly.

DR smoke passed all native audits. On the first six already observed hydro
cases, two-edge coupled deferral/recovery saved 627 MWh ENS and EUR 5.35m
in paired medians; local-only saved 131 MWh and EUR 1.19m. Coupled vs local
paired difference: -418 MWh and -EUR 3.49m. The higher non-ENS cost reflects
paid demand flexibility; no change in direct carbon. These are development
results only. The frozen 24-case DR holdout is running, followed by its
same-cohort 30 s offline HiGHS comparisons and paired summary. The ramp
bundle (six-case smoke then a fresh 24-case holdout) is chained after them
to avoid timing interference. Check output files before any relaunch.

DR fixed validation completed: 22/24 unseen critical scenarios improve and
two tie, no pointwise ENS deterioration. All original constraints pass
(max residual 6.83e-13), including complete final recovery. Paired medians
coupled vs control: -583.69 MWh ENS, -EUR 5.175m net cost, +EUR 211.64k
excluding ENS penalties, unchanged territorial CO2 and border exchanges,
+0.394 ms warm end to end. ENS p90 improves from 5,254 to 3,955 MWh.
Coupled vs local-only: -463 MWh and -EUR 4.404m paired medians; both use
the same control with hydro terminal inventory preserved. Not yet a
comparison to MILP. The reference runner initially expected optional
cohort stats absent in the reused manifest; only logging was repaired
and the 24-case offline solve restarted, without rerunning decisions.

The ramp experiment is queued after all 24 DR references, with a six-case
smoke then the independent native_ramp_v1 holdout. After ramp validation,
`benchmark_native_thermal_floor.py` compares the exact ramp-constrained
minimum thermal trajectory at our fixed integer commitment (ignoring the
nodal balances) to the observed HiGHS thermal use on the fully measured
hydro cohort. This separates forced excess from dispatch that could
in principle move; remaining network/service constraints can only
raise the floor. Results go to `native_hydro_v1/thermal_dispatch_floor.json`.

A separate `benchmark_native_dr test --max-delay 4` sensitivity is queued
after the thermal-floor assessment. It limits every NEW deferral/recovery
pair to four hourly steps, with no modification to the original benchmark
constraints or saved headline result. It also checks the WHOLE plan's
overdue volume at each zone-hour with cumulative recovered energy by t
minus cumulated deferrals by t-L for L = 2, 4 and 8. Any original-plan
violation is reported separately. Read `native_dr_v1/test_delay4.json`;
do not conflate an incremental four-hour cap with certification of a
global four-hour cap. All commands are already staged sequentially, so
check the files/active commands before running again.

17:35 UTC scheduled iteration: reference comparison on the DR holdout is
complete (24 matched cases, none proven optimal at 30 s). The coupled arm
moves the median incumbent-relative gap from 86.45% to 62.86%, and the median
absolute gap from EUR 32.82m to EUR 27.27m. Median paired ENS difference versus
the incumbent falls from +322.22 to +15.38 MWh, but paired territorial CO2
difference stays +52.19 kt. One case was within 5% before and after. The
paired median regret interval based on incumbent and dual bound is EUR
27.27m to 33.42m for the coupled arm.

Independent 24-case ramp validation: both single-hour and same-source
multi-hour actions improve cost on 18 cases, with equal paired median gain
EUR 6453, territorial CO2 reduction 40 t, unchanged ENS and audit residual
6.82e-13. Multi-hour moves actually executed in only 2 cases; no median
incremental gain. Do not select the bundled variant. The queued follow-ups
timed out while awaiting the ramp result, and were relaunched sequentially
as Python modules: thermal floor first, then four-hour DR sensitivity.

Thermal lower-envelope check finished on the separate hydro cohort (24
matched scenarios). Every case has a minimum thermal trajectory at our
fixed on/off vector above the FULL thermal output of the 30 s incumbent.
Per-case share of excess forced by this ramp/minimum-output floor:
median 73.44%. Paired medians: 72.32 GWh actual excess, 47.41 GWh floor
excess, and 16.15 GWh actual-minus-floor. These are not additive medians.
The floor ignores balances and network constraints; this makes it a
lower bound and it does NOT prove why the monetary gap exists. Nevertheless,
no continuous dispatch on those fixed commitments can match incumbent
thermal use on those 24 dates. This native critical cohort does not
contradict the earlier fixed-binary diagnosis on a smaller model.

Next planned controlled experiment: with the best service-first repair
and paired baseline fixed, test deleting/shortening one discretionary
thermal on-block at a time (not individual bits). Enforce initial
commitment, minimum up/down durations, costly startups, capacity and
ramp-up/down edges; rebalance with already available zero-carbon output
and routes. If an already on unit cannot accept its own shortened ramp
envelope or a deficit develops anywhere, reject the complete candidate
and leave the original plan intact. Learn/rank candidate block proposals
from input physics or solver-free outcomes only; reference files remain
strictly offline. First test on exposed hydro/ramp cases, then freeze
budget and test on a new disjoint critical set. Separate demand report
sensitivity still running in session 16462; no simultaneous timing run.
At 17:39 UTC, sent the user the matched DR incumbent comparison, not
yet this different-cohort thermal result; combine with the next
validated experimental finding rather than sending consecutive pings.

18:05 UTC scheduled iteration: 4-hour sensitivity completed on the same
24 critical DR scenarios. Limiting newly added recovery to <=4 hours
preserves the gain in 21/24 cases, with paired median -218.49 MWh ENS,
-EUR 1.888m net cost, +EUR 77.17k cost excluding ENS, unchanged direct
CO2, and +0.361 ms warm. Exact constraint audit residual 6.82e-13.
Separate full-plan cumulative overdue audit found 0/24 violations at 4 h
in BOTH original base and capped coupled arm (19/24 at 2 h in capped arm,
0/24 in original). Most of the unconstrained benefit therefore depends
on deferrals beyond four hours; do not combine this sensitivity with
the headline. No new HiGHS labels were consulted.

First commitment-pruning development run launched (6 already exposed
hydro cases, benchmark_native_commit_prune.py). Native model has initial
state and separate startup/shutdown ramps but no minimum on/off duration
constraints; do not invent them when reproducing the current benchmark.
Whole-block removal and adding start/end trims up to 4 hours compete with
the identical service-first base, including DR. Each candidate is
transactional: insufficient spare generation or route headroom rejects
it, plus exact original-model objective/restriction audit. Greedy,
solver-free and no reference access. Outputs:
results/native_commit_prune_v1/dev.json, session 54683. No test yet.

Pruning development completed: 6/6 cost wins for both arms, unchanged
pointwise ENS, audit max residual 5.40e-13. Whole-block arm paired medians
-EUR 1.567m, -5,404 t direct CO2, +2.70 ms warm; edges arm -EUR 1.479m,
-5,190 t, +3.90 ms warm. Carefully note that edge variants can displace an
eligible whole block under the fixed candidate budget; it need not dominate.
Tiny negative spill caused by floating subtract was clipped during allocation
for validation (sub-1e-14 scale; original audit passed). Frozen both arms
and 128 proposal cap. Session 21720 builds a 24-case blinded manifest
excluding every earlier native cohort, then runs the full audit in
native_commit_prune_v1/test.json; stdout/stderr in test.log. Do not
concurrently time other jobs. At next check validate outcome and consider
same-cohort 30 s offline HiGHS replay and real fresh-process latency.
User already received constrained DR sensitivity and thermal-floor
diagnosis (not the development-only pruning numbers).

18:12 UTC follow-up design, after freezing the 24-case commitment test:
the fixed-neighbor evaluator can reject an earlier shutdown just because
the previous hour was above the shutdown cap. Compare on already exposed
development cases with a short-window interval pass. For candidate u[t],
replaceable surplus s[t] sets allowed p'[t] in
[max(Pmin*u[t],p[t]-s[t]), min(Pmax*u[t],p[t])]. Intersect forward with
[prevLow-down[t],prevHigh+up[t]] from fixed initial output and one fixed
right-end hour; reconstruct the lowest trajectory backward using
max(reachableLow[t-1],p'[t]-up[t]). Local spill-only replacement first,
to keep flows/storage/DR/ENS unchanged. Check new startup costs and audit
the native objective and equations. Compare at the same edit budget,
with exact late-start and early-stop boundary tests. A small exhaustive
check outside the benchmark is encouraging but does not constitute
native validation. Do not mix this development arm into the frozen test.
Offline 30 s reference replay queued for the 24-case commitment holdout after its full audit (session 28415, three workers, no concurrent timing). At next scheduled wake check refs30.log and measure the paired gaps before messaging.

18:13 UTC: blind 24-case commitment pruning audit completed. Both arms
improve cost in 22/24 and tie the baseline in 2/24, with exactly unchanged
ENS in every zone-hour. Whole-block paired medians: -EUR 1.563m and
-4,704 t direct CO2, +2.62 ms warm. Whole + trims of up to four hours:
-EUR 2.044m and -6,493 t direct CO2, +4.34 ms warm. The latter p90 paired
changes are -EUR 0.509m, -2,504 t and +8.18 ms. Maximum audit constraint
residual 4.55e-13 in both arms. Not a gain vs HiGHS and not a cold
latency result. Hold the user update for the same-cohort HiGHS comparison
already queued, unless asked in the meantime.

18:35 UTC scheduled iteration: reference confirmed on the same 24 pruning
cases (HiGHS 30 s, only 2/24 optimal; median including build 37.80 s,
parallel references not a fair runtime comparator). Relative p50 of paired
gaps: 127.13% control, 123.75% whole blocks, 122.87% with trims. Absolute
p50: EUR 27.14m to EUR 26.28m versus incumbent; new bound-based absolute
median regret interval EUR [26.28m, 26.30m]. P50 ENS delta stays +332.88
MWh and p50 direct CO2 delta goes from +54,530 to +49,930 t versus
incumbent. One case within 5% in each arm. Do not compare directly with
62.86% on the distinct DR cohort. Sent to user: matched cost/CO2/ENS
improvement and +4ms warm, with prominent caveat about the 5% target.
Results in native_commit_prune_v1/paired_refs.json.

Interval-ablation run launched in session 74417 on six exposed hydro
development cases. It compares additional local-only trimming with 0 vs
2 adjacent flexible hours starting after the same frozen edges arm.
Both use identical candidate ranking, cap of 128 and same dispatch
intervals on edited hours. The interval arm reconstructs the maximal
feasible thermal trajectory rather than the minimum, thus adjusting the
context as little as possible; savings are not confounded by optional
thermal reductions. Local replacement keeps lines, storage, market,
demand response and ENS fixed. Original model audit on all arms.
Outputs native_commit_interval_v1/dev.json and dev.log. Check local2
minus local0 per case, not just each versus the initial control. No
lookahead from the HiGHS replay into candidate decisions.

18:55 UTC (first verified 10-minute scheduled run): native interval
ablation finished. Local fixed-neighbor and local +/-2-hour arms accept
the same number of edits in each of the six development cases and yield
identical cost, ENS and direct CO2. Synthetic ramp-boundary check passed.
Keep the local interval method in reserve rather than running a blind
24-case test for a method with no development signal.

At the user's request cadence is now every 10 minutes without overlapping
experiments. Started an actual neural model improvement rather than
another purely hand-ranked pruning variant: benchmark_native_commit_learnrank.py.
An 18-input, two-hidden-layer network ranks candidate shutdown edits by
their expected savings. Training targets are single solver-free audited
arithmetic edit attempts on 24 exposed hydro cases (0 for rejected).
The model sees only native inputs or the currently constructed plan;
no HiGHS labels/ref files, training or inference calls. Full native
audits are applied to final schedules. Compare to the identical fuel
ranking at 32 attempts, and to 128 edits as resource-quality control.
Session 6369 runs training and then a separate 24-case exposed ramp
development comparison sequentially. Check train.log and dev_test.log in
results/native_commit_learnrank_v1. Only reserve new independent cases if
this wins against the 32-proposal comparator without worse service;
include feature calculation/model time in all latency reports.

19:05 UTC: neural ranker trained on 5,593 solver-free rollouts (1,903
accepted) from 24 exposed hydro cases. On the disjoint 24 exposed ramp
development cases, compared with fuel-ranked 32 attempts, neural 32 wins
23/24 (one loss), paired medians -EUR 676,228 and -1,750 t direct CO2,
unchanged ENS, +14.34 ms warm. Against the 128-attempt fuel baseline,
neural 32 wins only 2/24 and adds median EUR 435,231, 1,244 t and 12.94 ms;
do not promote. All native audits passed (max 6.82e-13).

Started the next experiment in session 59740: reuse the frozen network,
cache same node-hour renewable headroom once via Numba rather than
recomputing per candidate, and include a strong no-training comparator
using the same coverage and economic descriptors at budget 32. The dev
runner verifies cached vs original features within 2e-6 and records slow,
fast, physics32, fuel32 and fuel128. Review per-case exact plan metrics,
not just relative medians. Output native_commit_learnrank_v1/dev_fast.json
and dev_fast.log. Assess need for blind holdout only after checking the
quality-latency frontier against physics32 and fuel128.

19:09 UTC dual-bound verification: the active offline native producer
uses final Pyomo result.problem.lower_bound independently of incumbent
storage; the separate legacy matched-budget producer is not on this path.
Checked 48 cached matched pairs; bounds were finite and did not exceed
the best validated feasible objective beyond tolerance. Wrote
validated_bound_intervals.json in DR and pruning results. Zero of 24
certified within 5% on either cohort (same-sign, non-near-zero intervals
only; 19 and 24 comparable, respectively). Report absolute regret for
all, no relative certificate for intervals crossing zero. Do not edit
unrelated reference runner. Keep cached references frozen per cohort.

Fast ranker dev run initially hit a Numba float(bool) type error before
timing any scenario. Replaced with explicit 0./1. literals; session 73120
retries identical 24 cases. Check dev_fast_retry.log and dev_fast.json.

19:15 UTC: cached descriptor replay is proceeding on development; first
13 completed with identical neural decisions and cache assertions. No
promotion or message on partial data. New equal-budget 64 and 128
comparisons queued after the 32-proposal replay fully validates
(session 33622). Same frozen neural weights, paired physics-informed
ordering and fuel baseline; no retraining or solver. Output
native_commit_learnrank_v1/dev_budget.json. This tests whether rank
quality survives a less restricted compute budget. Keep the two timed
experiments sequential (queue verifies all 24 objective equalities).

19:25 UTC: cached neural32 validated on all 24 development cases.
Exact objective, ENS and direct CO2 equality to the uncached network;
paired warm speed-up 15.85 ms. Against physics32, neural32 wins only
8/24, with paired median +EUR 36,948, +117 tCO2, identical ENS and
+0.48 ms. Against fuel128 it is faster by only 0.42 ms, with paired
median +EUR 435,231 and +1,244 t. Not a promotion and no blind test
of this weak variant. The six-arm 64/128 comparison is actively
progressing in dev_budget.log; no duplicate run.

Queued a distinct 64-attempt experiment once budget timing is complete
(session 31939): adaptive reranking every eight actual attempts versus
one-shot neural ordering. In both arms stale overlapping edits are
skipped without consuming a transactional attempt; same initial
candidate set and the same frozen weights. Refresh current replacement
headroom after accepted edits have used shared surplus/line capacity.
Check native_commit_learnrank_v1/dev_refresh.json and dev_refresh.log.
No benchmark jobs overlap; no reference calls or labels involved.

19:35 UTC scheduled iteration: six-arm budget run had stopped at 4/24;
its process no longer existed and the previous command ID was lost.
Restarted on the same exposed cases in 39717. The auditor now builds
the original Pyomo model once per scenario and reloads all variables
for each candidate; the exact constraint and objective checks are
unchanged and outside measured decision latency. Added opt-in atomic
per-scenario checkpointing (--resume) so interruptions cannot discard
finished audits; development outputs dev_budget.progress and
dev_budget_retry.log. Do not mix earlier partial logs. Refresh job
31939 was still waiting with a finite timeout; check its log and
paired budget output before any restart. No user ping for a first
transient interruption which was handled without their intervention.

19:45 UTC scheduled iteration: checked the previous jobs; no Python
process or saved budget row remained. A detached launch also terminated
with its shell, so restarted the six-arm comparison in a foreground
session with atomic per-scenario resume and unbuffered output. First
three complete rows confirmed; check dev_budget_foreground.log and
dev_budget.progress before resuming. Deferred adaptive refresh until
budget timing finishes. No new comparative conclusion from partial data.

Budget comparison now complete (24/24 audited; max 6.83e-13).
Paired neural64 minus physics64: median EUR 0, CO2 0, +0.38 ms
warm (11 wins, 11 losses). Neural128 minus physics128: -EUR 53,886,
-194.4 tCO2, +0.37 ms (14 wins, 8 losses). Neural128 minus the
stronger fuel128 baseline (edges): +EUR 121,025 (p90 +EUR 805,850),
+19.44 tCO2, +0.50 ms (9 wins, 14 losses). ENS identical case by
case in all comparisons. No promotion or blind evaluation. Adaptive
rerank started sequentially in session 72063; use dev_refresh_foreground.log
and dev_refresh.progress. If no gain against fuel128, switch to
learning joint edits with the physics of shared replacement capacity
rather than iterating the same isolated ranking.

19:55 UTC: adaptive64 completed all 24 development audits (max
6.83e-13). Versus fixed64 at equal actual attempts: paired median
+EUR 22,946, +77.76 tCO2, +4.945 ms warm, identical ENS in every
case (4 cost wins, 14 losses). Versus fuel128 (edges): +EUR 102,736,
+5.322 ms, unchanged median CO2 and pointwise ENS (9 cost wins,
14 losses). No gain from refreshing the existing score. Neither
model was validated blind.

Next hypothesis: score the outcome of interacting edits rather than
refreshing a score trained on isolated edits. Implemented an initial
solver-free diagnostic (not a learned arm): after the same 64
fuel-ranked attempts, evaluate two disjoint 32-attempt continuations
from the shared feasible state, one prioritizing avoided fuel and
one shorter cuts; keep the lowest-cost resulting schedule. Compare
to a single 64-attempt continuation at the same <=128 call limit
and against exact native audits. Started 13772, output
native_commit_learnrank_v1/dev_suffix_fork.json (--resume).
If the alternate branch regularly wins but the arm cannot beat
fuel128, use realized continuation differences to diagnose the
opportunity before training a policy to pick a branch.

Suffix fork finished: one win, 13 losses, 10 ties versus fuel128
across the same 24 development cases. Alternate selected in 5/24.
Paired median +EUR 27,328 (p90 +EUR 310,280), +97.2 tCO2, +0.041 ms
warm; ENS identical pointwise; max violation 6.83e-13, max calls 128.
Do not train on this weak branch label or test it blind. The next
experiment should change the feasible actions, not the ranking or
allocation of the same cuts: turn a plant off jointly with a
ramp-feasible replacement from an already-on cheaper/cleaner unit,
in addition to currently allowed renewable replacement. Preserve ENS,
net cost and direct CO2 gates, and use matched audit against fuel128.

20:05 UTC: mixed128 completed 24/24 development cases. Same 128
fuel-ranked candidate budget as edges, but an accepted cut may use
nuclear headroom and already-on cheaper thermal within exact inbound
up/outbound down ramps after exhausting unused renewable generation.
No LP/MILP in inference; no labels. Cost and direct CO2 improved
on 24/24 versus edges, paired -EUR 1,029,493 (p90 -143,024) and
-3,995 tCO2 (p90 -456), with identical zone-hour ENS. Warm elapsed
+0.072 ms median and +2.10 ms p90 from same-run pairs; max exact
audit residual 6.83e-13. This is a new decision rule, not evidence
of a gain from learning. No claim about distance to the MILP yet.
Froze module recipe and initiated blind-cohort enumeration (80837)
with unchanged size band and criticality cutoff, excluding all
earlier native cohorts. Test all remaining candidates provided there
are >=8; do not lower severity thresholds or tune on the remainder.
Check native_commit_mixed_v1/freeze.log, cohort.json and test.progress.

Blind cohort freeze verified: exactly 14 previously unused top-decile
cases in the unchanged size band. Earlier enumeration failure was a
missing dev key in a previous manifest, fixed by accepting absent
keys; no filtering changed. Active session 18297. If interrupted,
resume the same cohort and output before changing any recipe.

20:15 UTC: blind mixed128 comparison complete, manifest identity and
module hash verified. Cost and CO2 improved in all 14 cases over
fuel128 (edges); paired median -EUR 788,436 (p90 -222,696), direct
CO2 -3,040.27 t (p90 -970.23); zone-hour ENS unchanged; +0.0331 ms
warm (p90 +0.2626). Max residual 4.55e-13. Shared warm decision times
around 70 ms. No cold result yet. Told Théo the verified outcome,
explicitly credited to the decision rule, not learned importance.
Offline HiGHS 30 s run started with 3 worker processes (76010);
do not overlap timing. New summarize_native_frozen_refs module
pairs same UUID/path and checks certificates; run after refs.

20:20 UTC user requested status. Offline reference complete: 14/14
incumbents (one solver optimal; 30 s time budget). Edges vs mixed128
median percentage above incumbent 103.09% -> 92.67%; cost median
absolute difference EUR 20.47m -> 20.31m. Certifiable relative
interval on 12 compatible-sign cases, zero certified within 5%.
Remaining paired ENS +73.34 MWh (unchanged) and CO2 +33,287 t
(vs +36,732). paired_refs.json regenerated by the new module. The
gap_decomposition.json splits each case using its native VOLL and
dt, verifies against graph cost excluding ENS: penalty difference
median EUR 0.491m; non-ENS gap median EUR 17.687m and positive in
14/14. These component medians do not sum to median total gap.
Reported status and diagnostic to Théo.

Next iteration: objective component breakdown, especially thermal
fuel vs starts, nuclear, spill and market revenue. Reference archive
stores aggregate generation only; to reconcile exact components,
save them from original populated Pyomo variables during reference
solves, and compute the same on frozen solver-free plans for audit.
If solver incumbents change during re-runs, report paired results
as a separate diagnostic and do not silently replace the 30 s archive.
No further tuning on these 14 holdout cases. Use earlier exposed
cohorts for decision rules; reserve a new cohort before promotion.

20:25 UTC: exact thermal variable-cost split on the original HiGHS
archive, without rerunning it: every case has a uniform thermal
variable cost across active zones, and the benchmark direct CO2
factor maps to total thermal output. Verified reference CO2 against
saved thermal MWh. Median extra thermal variable cost (fuel,
variable O&M and priced CO2) EUR 8.888m, positive 14/14; remainder
(after excluding ENS and thermal variable cost) median EUR 8.238m.
Thermal variable cost is 49.28% of the aggregate non-ENS gap, not
of the median. Saved fuel_gap_exact.json. The promised exact
breakdown of startups vs spill, exports and other components is
in progress: added optional objective flattening on populated
native models after audit/timing or after offline solves. Replay
of frozen plans and then separate HiGHS attribution runs sequential
in session 86663, under native_commit_mixed_v1/attribution. Existing
30 s reference results untouched. First five component audits passed.
When complete run:
  python -m research.decision_contracts.summarize_native_objective_components research/decision_contracts/results/native_commit_mixed_v1
Do not use these results as labels. No user update before full split.

20:35 UTC: completed reconciled objective component replay and
separate HiGHS runs. Frozen cost, ENS and direct CO2 reproduce at
tight tolerance on all 14. Eight 30 s reference objectives changed,
so do not substitute those for original references. In new run,
paired median thermal variable +EUR 8.745m; startup +EUR 51,787;
overgen discard +EUR 4.841m; foregone export revenue +EUR 2.509m;
renewable spill +EUR 0.369m. Thermal variable, overgen and exports
are positive on all 14; amounts are separate medians, don't sum.
Told Théo. Detailed JSON under attribution/attribution_summary.json.

Started new no-solver decision experiment 56652 on the exposed
ramp cases only: after mixed128, remove local overgeneration paired
with an equal decrease in thermal or nuclear output. Compare
individual hours vs contiguous 8/4/2/1-hour blocks; blocks preserve
all interior ramps and check both boundaries, locked commitment and
line flows, exact zone-hour ENS. Progress: native_commit_learnrank_v1
dev_overgen_trim.log and dev_overgen_trim.progress. If no gain or an
insufficient gain, test moving otherwise discarded power to export
only through checked signed path room and same-hour border capacity.

The local trimming test finished: point and block plans are
identical across all 24 development cases. Both improve just one
case vs mixed128 (-EUR 9,471 and -10 tCO2); medians unchanged,
ENS identical, no promotion. New solver-free export test 16766
routes existing overgen (and an ablation also using curtailed
wind/solar) to the border along the full native tree, strictly
respecting signed residual line capacity and hourly import/export
mutual exclusivity. Existing imports are displaced before exporting,
and each move is gated by net objective gain. Same generation
from combustion and zone-hour ENS. This was launched after the
trim output was complete, not in parallel. Check dev_overgen_export
files in native_commit_learnrank_v1.

20:45 UTC: same-hour export test first failed on Numba bool-to-float
conversion, corrected before measurement. Retest exact on 24 cases:
overgen-only made 2 moves, overgen+wind/solar 4; median cost gain was zero, and ENS and CO2 unchanged. Same-hour export has limited scope at current dispatch.
Next test 82514 stages recoverable surplus in local storage and sends
it later to export along the full tree. Checks line limits, market
capacity and mode, storage limits and retained terminal state
without changing thermal power or service. Runs a positive two-hour
synthetic check then 24 exposed cases. See dev_overgen_bridge.log.
No overlap, no solver/label use in decision making.

20:55 UTC: deferred export finished, audited 24 exposed cases.
Two-hour synthetic check passed. Overgen only gained EUR 2,022 on
one case; adding renewable spillage won on three (best -EUR
334,992), median zero gain. ENS and direct CO2 identical per case.
No blind promotion. Immediate export had a EUR 2,706 best gain on
one case, so neither variant is a broad solution.

New same-edit-budget test: 2-hop vs 4-hop replacement routes for
thermal shutdown in mixed128. Short routes retain exact baseline
ordering; padded path representation, signed native residual
capacity each edge. New module benchmark_native_commit_route,
session 81441, exposed ramp 24, output dev_commit_route.json in
native_commit_learnrank_v1. Require route2 objective, CO2, ENS
identical to mixed128 on all cases before interpreting route4.
Do not claim 4-hop reduces the gap without a paired comparison.

Route2 exactly reproduces mixed128 cost, ENS and direct CO2 on all
24 development cases. Route4 lowers cost and direct CO2 on all 24,
paired median -EUR 1,117,082 (p90 -692,667), -3,355 tCO2, identical
pointwise ENS. Warm overhead +3.68 ms versus mixed128, +1.89 ms
versus the same 2-hop representation. Exact residual 6.83e-13.
Still a rule rather than learned benefit; no user ping until new
cohort result. Original 88--164 size stratum is exhausted, so
started freezing an independent larger 165--220 zone top-decile
cohort (24 cases, same percentile within new size bracket; report
the actual threshold and distribution shift). Session 12552,
native_commit_route_v1/freeze.log then test.log and test.progress.
Resume this cohort exactly if interrupted. Next learning experiment:
use outcome from the mixed arithmetic transaction, not MILP, to
learn when the 4-hop expansion is worth its added latency; compare
against a simple headroom or size gate, on exposed cohorts only.

21:05 UTC: the planned 165--220-zone stratum was empty. Verified
all 5,000 current archive instances have 4--132 zones; do not
claim a larger benchmark. Froze a separate 64--87-zone cohort,
24 unused cases out of 48 meeting both the new size-band top-decile
criterion and the old absolute criticality cutoff (0.45508). Anchor
and long-path rule unchanged. Session 51250, test_64_87.log; resume
same manifest after interruption. Larger grids will require independent
generation rather than silently relaxing the archive selection.

The learned route gate trained successfully before holdout timing:
5,593 paired attempts on 24 historical exposed hydro cases, 1,545
positive benefits from long routing. Target is realized arithmetic
gain of 4-hop minus 2-hop mixed128 for each candidate, no solver
or external data. Test budget 48 of the same top 128 edits eligible
for long paths, compare a deterministic physical priority and all
128 long; control candidate order is unchanged. Checkpoint route_gate.pt
under native_commit_learnrank_v1. After holdout job completes, run
  python -m research.decision_contracts.benchmark_native_commit_route_gate --resume --phase test --limit 0 --cohort research/decision_contracts/results/native_ramp_v1/cohort.json --output research/decision_contracts/results/native_commit_learnrank_v1/dev_route_gate.json
Do not use the 64--87 cases for gate selection.

Independent route4 result confirmed: frozen module hash and all
24 IDs match. Route2 duplicates mixed128 cost, ENS and direct CO2
exactly. Route4 lowers cost and CO2 on 23/24 (one tie):
paired -EUR 1,150,176 (p90 -467,971), -3,665.95 tCO2
(p90 -1,275), identical ENS in every zone-hour. Warm overhead
+2.3878 ms (p90 +5.7468) vs original and +1.1201 ms vs route2.
Max native audit residual 3.42e-13. Told Théo; not proof of a neural
benefit and no paired MILP for this cohort yet. The gate comparison
has now launched (58307) on exposed ramp cases 24/24, after previous
timing output was generated. Follow with offline HiGHS 30 s
references on the independent route cohort after gate timing ends;
no concurrent timing experiments.

21:15 UTC: missing previous command on reconnect, restarted gate
with --resume in session 15862; all 24 development rows complete.
Neural48 vs same-budget physics48: 18 cost wins, 4 losses, 2 ties;
paired median -EUR 306,697 (p90 +78,555), -964 tCO2, identical
ENS, +0.372 ms warm (p90 +9.386). Versus always-four-hop route4:
+EUR 177,480, +694 tCO2, +0.402 ms warm; one cost win, 22
losses, one tie. No speed/quality promotion, nor proof of benefit
against a strong enough physical selector. Exact audit <=6.83e-13.

Offline paired HiGHS for independent 64--87-zone cohort started
87559, 3 workers, output native_commit_route_v1/refs30 and refs30.log.
Keep timing jobs sequential. Prepared route4_fast with compiled
path setup but same tree traversal, ordering and per-edge signed
headroom; test next for exact plan equality and warm gain instead
of assuming a neural gate is needed for latency. The next stronger
rule for the gate should account for capacity into the target and
reachable renewable plus feasible nuclear/thermal margin, not only
the original one-neighbor renewable descriptors. Do not select any
recipe on the independent holdout.

21:25 UTC: references complete on 24 independent 64--87-zone
cases, 24 incumbents and 3 solver-optimal at 30 s. Paired median
percentage above incumbent mixed128 -> route4: 87.79% -> 84.43%.
Median absolute gap EUR 18.83m -> 16.74m; conservative median
upper absolute regret EUR 16.75m; zero cases certified within 5%.
ENS excess unchanged +301.82 MWh; direct CO2 excess +29,864 ->
+25,692 t. No compute-time comparison to the parallel HiGHS
references. Reported to Théo with learned gate negative vs full
four-hop decision rule. Keep schedule active.

Compiled route timing now underway after refs (49784). Matching
route arrays and exact traversal order verified on all 24 exposed
cases; first eight native plan audit rows match. Output
native_commit_learnrank_v1/dev_route_fast.json; resume if needed.
Prepared but did not yet run freeze_native_route_large: generates
a deterministic seeded, separate 165--220-zone cohort using native
generator with only graph size and feasibility generation guards
changed, selects >= previous criticality floor and top decile, checks
native decoder compatibility. Run after current timing; report it as
separately generated rather than an archive cohort.

Compiled routing completed: route arrays and ordering exactly
equal on all 24 development inputs, and audited objective, ENS,
CO2, accepted count and route count exactly identical for all 24.
Paired warm speed-up 2.159 ms (all 24 faster; p90 delta -1.449 ms).
This is a low-level implementation win, not an added learned
decision. Started large cohort generation (6702), check
native_route_large_v1/freeze.log and cohort.json; run fast-vs-route4
as first exact quality/latency check if freeze succeeds. Do not mix
such generated scenarios with archive comparisons. No new ping yet.

21:38 UTC / user: switched to one iteration per hour, day and
night, next 23:00 Europe/Paris. Update the active manuscript
research/decision_contracts/solver_free_scheduling_v6_extremes.tex
with key verified results only. Native section is delimited by
BEGIN/END NATIVE BENCHMARK RESULTS. Updated abstract, methods,
two holdouts, learned selector comparison, reference limitations
and exact component attribution; synthetic results kept separate.
No PDF yet: cached Windows Tectonic bundle lacks several fonts
and its external relay DNS is unavailable. The TeX source remains
portable and is the authoritative document.

Generated larger cohort succeeded: 384 candidates, selected 24
critical native cases of 185--210 zones at score floor 0.45508.
See results/native_route_large_v1/cohort.json. No performance
measurement yet. At next wake run benchmark_native_commit_route_fast
using that manifest and a distinct test output (with --resume), then
time cold separately and compare paired offline HiGHS after timings.

2026-12-03 22:00 UTC hourly run: started the fixed, 24-case large
holdout experiment (route4 and route4_fast with matched audit).
Foreground session 56427; resumable scenario JSONs under
results/native_route_large_v1/test.progress. Do not start a second
timing run until this one exits; if no longer running, resume the
same manifest and output, preserving completed records. Cold timings
and reference solve strictly after this warm run. No manuscript edit
until the cohort is complete.

2026-12-03 22:11 UTC: full 24-case large validation complete; matched
manifest UUIDs and complete audits. Route4_fast exactly matches route4
for all cost/service/emissions metrics, counts/routes and audit. Paired
warm median -8.568 ms, faster 21/24; p90 +2.508 ms; absolute 184.37 ms
median / 1.189 s p90. Against short renewable-only edges: -EUR 4.566m,
-16,399 t direct CO2, equal zone-hour ENS, +0.849 ms median warm;
22 wins and 2 ties on both quality metrics. Comparison changes both
route reach and replacement supply. Maximum audit 5.12e-13.
See native_route_large_v1/paired_fast.json. Active TeX updated.
Started separate offline HiGHS refs30, foreground session 17603; wait
before timing any more methods. For marginal depth in this large band,
compare matched mixed128 and route4_fast with a separate artifact.

2026-12-03 22:20 UTC: offline refs30 complete on the 24 large cases;
24 incumbents, no optimal certificate; not used by any inference.
Edges -> route4_fast paired median relative gap 34.74% -> 23.36%;
absolute cost gap EUR 11.97m, conservative median absolute regret
upper bound EUR 42.98m, 14 relative bounds usable, none certified
within 5%. Route4_fast vs incumbent paired medians: -2405 MWh ENS
and +56,382 t operational direct CO2. Parallel reference latency is
not comparable to inference. Results in paired_refs.json and active
TeX. Next isolate two-link vs four-link with same mixed supply on
this size band, and measure cold per process sequentially. The 5%
goal remains open.

2026-12-03 23:00 UTC hourly run: started pure 2-vs-4-link ablation
with the same mixed supply, ordering, and candidate budget, on the
existing large 24-case cohort (not a fresh validation). Also check
route2 equivalence to mixed128 on the same instances and route4
equivalence to the preceding implementation. Foreground 68915.
Protocol: benchmark_native_commit_route --resume --phase test
--limit 0 --cohort results/native_route_large_v1/cohort.json
--output results/native_route_large_v1/depth_test.json (paths
relative to research/decision_contracts). No overlapping timings.

2026-12-03 23:16 UTC: pure depth comparison complete on same frozen
24 large cases. Matched route2 and mixed128 quality/count/audit;
route4 reproduced previous route4_fast outputs. With same mixed
supply/order/128 edit budget and implementation, depth 4 vs 2
paired median -EUR 2.893m, -9,961 t direct CO2, equal zone-hour ENS,
+5.614 ms warm (p90 +9.611 ms); 22 wins and 2 ties on both quality
scores. Max audit 5.12e-13. Relative gaps to same 30s incumbents
30.00% -> 23.36%. Files depth_test.json, paired_depth.json,
depth_refs.json. Draft updated; no claim of independent replication
or learned gain. Next run cold process-per-instance timing of the
optimized four-link arm against mixed128, balanced order, and keep it
separate from warm runs / HiGHS jobs. Then test a stronger candidate
generator or non-learning flow-aware pruning on development.

2026-12-04 00:00 UTC hourly run: started process-cold pair benchmark
on the same 24 large scenarios: benchmark_native_commit_cold --out
research/decision_contracts/results/native_route_large_v1. Fresh
Python process per method and case, order reversed every other case,
one process at a time; OS and on-disk JIT caches not cleared. Parent
wall time includes process setup/exit; child time includes imports,
checkpoint loading and first inference. Compare each schedule's
metrics and edit count to the already-audited warm outputs before
checkpointing. No paper update until paired cohort is complete.
Session 10976, atomic cold.progress records. Recheck this session
at the next wake, or resume the same command only if it exited.
Early arms take about 1--2 minutes each on this computer; cannot
infer typical latency or a method difference from partial results.

2026-12-04 01:00 UTC run: resumed cold benchmark at 31/48 checkpoint
records after previous session was gone, with exclusive file lock.
One mixed128 run exceeded 240 s (large_022; cold_timeout_01.json),
then completed on a rerun with a 480 s cap. All 48 decision outputs
match prior audited metrics (cost, ENS, direct CO2, counts). Parent
wall medians 65.25 s mixed128 / 63.70 s compiled four-link; p90 150.07
/ 111.33 s. Paired parent -5.23 s vs paired child +1.78 s, and parent
paired median switches sign by execution order. Excluding the timeout
pair: parent 66.41 / 62.69 s. No cold-start speedup claim. Added timing
scope, retry, and caveats to active TeX. See paired_cold.json.
Next: return to quality improvements. On development, test rejecting
provably impossible candidates via signed incoming headroom bounds, or
stronger flow-aware ranking with matched evaluation budgets. No labels.

2026-12-04 02:00 UTC run: on 24 exposed ramp development cases,
screen4 vs base4 matched cost, ENS, direct CO2, accepted count and
audit exactly. Median 55 fewer full trials, -3.08 ms warm, p90
+1.88 ms. Refill4 continues down original order, recomputes bound
in current state, and runs no more full trials than base4 in any
case (128 ceiling). 22 wins and 2 ties each on cost and CO2; paired
median -EUR 183,798, -776.23 t, equal ENS, -0.520 ms warm, p90
+4.07 ms. Max audit 6.82e-13. Code benchmark_native_commit_bound.py,
outputs native_commit_bound_v1/dev.json and paired_dev.json.
Active TeX updated, result explicitly development only. Next freeze
a fresh seed for a size-matched critical holdout and run the already
fixed comparison with distinct artifacts; do not tune on scores.

2026-12-04 03:00 UTC run: generated 768 native cases using independent
seed 871604 and froze 24 critical cases (score >=0.45508, 181--211
zones), with distinct manifest UUIDs from the previous 24-case
holdout. On all cases screen4 equals base4 on audited quality and
accepted counts; paired median -45.5 full trials and -2.62 ms warm.
Refill4 uses no more full trials on any case, and wins on cost
and direct CO2 in 19 cases (5 ties each). Paired medians -EUR 327,322,
-1017.41 t CO2, equal zone-hour ENS, +0.798 ms warm (p90 +7.27
ms). Max audit 5.40e-13. Fixed rule, not learned. See cohort.json,
test.json and paired_test.json in native_commit_bound_large_v1.
Draft updated. Next obtain matched HiGHS 30s incumbents for this
cohort strictly for offline reference, then improve control of bulk
thermal surplus and test whether a learned selector adds value
against refill4 instead of against the old weak comparator.

2026-12-04 04:00 UTC run: distinct offline HiGHS 30s refs on same
181--211-zone holdout, all 24 incumbents, zero optimal or certified
within 5%. Base4 and refill4 median relative excess both 66.44%;
median paired change -1.047 pp. Median absolute excess EUR 13.77m
-> 13.52m; refill4 vs incumbents -1481 MWh ENS and +41963 t direct
CO2, seven cost wins both arms. Absolute median regret upper bound
EUR 39.43m; 15 negative net reference costs. Different cohort from
23.36%, not model regression. Draft updated. Next focus on larger
quality gains on exposed dev cases: test a path-aware learned
candidate order against refill4, same source set and budget,
without solver output. Alternative: implement cost-aware dispatch
allocation under unchanged commitments, targeting excess thermal.

2026-12-04 05:00 UTC run: solver-free 11-feature ranker trained on
8055 isolated edit rollouts (5771 positive) from 24 hydro cases.
The default ramp dev partition is the same IDs as hydro train;
strict overlap assertion caught this before fitting. Used disjoint
24 ramp test cases as previously exposed development, not new blind
validation. Same physical screen/resources/128 full trial ceiling.
Learned order lost on both cost and direct CO2 in 23/24 (one tie):
paired medians +EUR 313,072, +1310.15 t, same ENS, +1.807 ms warm
(p90 +4.60 ms), vs refill4. Actual trial counts median equal but
differ on 3 cases. Physical reweighting matches refill4 quality on
all 24; +0.396 ms warm. Max audit 6.82e-13. No promotion; draft
updated. Artifacts native_commit_bound_rank_v1/paired_dev.json and
seen_development.json; command benchmark_native_commit_bound_rank
train then --phase test --limit 0 with default ramp manifest.
Next test coordinated continuous redispatch at fixed commitments or
trajectory-level counterfactual ranking, not another static isolated
edit classifier. Keep final validation distinct and no LP/MILP calls.

2026-12-04 05:36 UTC requested extra iteration: fixed-commitment
four-link substitution of overgeneration or curtailed renewables
for thermal output above minimum; constant edits over 1 or 3 h,
at most 128 target windows after refill4. Ramps checked at both
window boundaries and signed flow headroom checked throughout.
Native ramp test split used as exposed development only.
subpoint vs refill4: paired medians -EUR 152784, -577.06 t direct
CO2, identical zone-hour ENS, +1.515 ms warm (p90 +5.316 ms),
24/24 lower cost and CO2. Savings primarily thermal fuel (median
-EUR 144824); cost of dumping overproduction median unchanged.
subblock: -EUR 53544, -206.37 t, same ENS, +0.786 ms warm
(p90 +5.632 ms), 23 wins and one tie. Point beats block on 22/24.
All constraint and objective checks passed (max residual 6.82e-13).
No solver call, no promotion yet. Implementation
benchmark_native_fixed_substitution.py and results
native_fixed_substitution_v1/dev.json and paired_dev.json.
Next: freeze subpoint exactly as tested and validate once against
refill4 on new large extremes (new generator seed, no tuning);
if it passes, quantify relative savings using a separately fixed
offline HiGHS reference. Not evidence of learned improvement.

2026-12-04 07:00 UTC, on PC reconnection: verified the frozen
affine/ReLU arithmetic implementation of the one-hour substitution
pass against the same discrete controller/budget and upstream anchor.
On the 24 exposed 89--129-zone native development instances, compared
all final plan arrays and counters (max numerical residual 5.69e-14
in internal power units relative to original; objective diff zero;
max original-model constraint residual 6.82e-13). Warm incremental
substitution pass median +0.0046 ms, p90 +0.0085 ms from 10 alternating
pairs per case; not cold or full-pipeline runtime. Draft updated.
See benchmark_native_weight_programmed.py and
native_weight_programmed_v1/dev.json. This does not replace the
upstream anchor or the discrete controller and is not learned.

After equivalence finished, launched benchmark_native_weight_order
--out research/decision_contracts/native_weight_programmed_v1/ordering
in command session 91229. The fixed menu has four target orders;
a small gate predicts their full solver-free rollout cost relative
to the original order; compares with fixed orders at same 128
target limit. 24 native ramp dev cases train; 24 disjoint previously
exposed ramp test cases are development evaluation, not blind.
A one-off wake at 08:08 Paris should check/resume, not duplicate.
Independent large subpoint validation still pending; serialize the
timed runs. Candidate unmodified for that test.

2026-12-04 07:07 UTC: order gate completed (24 train, 24
disjoint exposed development). Targets derived from full rollouts
of four orders, same committed dispatch and at most 128 targets.
Actual counts match for every case. vs original order: paired
medians -EUR 174524/-675.76 t direct CO2/exact same zone-hour ENS.
The training-selected fixed recipe 3 gets these same paired medians.
Gate vs recipe 3: 3 cost wins, 1 loss, 20 ties, median zero;
mean -EUR 215.69/-0.70 t; zero ENS change. Against simpler fixed
orders 1 and 2, mean +EUR 24.79. Gate and menu cost 1.753 ms
median, not end-to-end. Gate not promoted. Draft updated.
See native_weight_programmed_v1/ordering/summary.json.

Started unchanged subpoint vs refill4 independent large validation
after gate finished, in command session 36698, seed 871605,
results/native_fixed_substitution_large_v1/{cohort,test}.json.
Resume same command with --resume only if no active process and no
finished test.json. This tests the unfitted original substitution,
not the order gate or the alternative stronger fixed order.

Next after active 36698 (frozen seed 871605): run
benchmark_native_weight_swaps --out research/decision_contracts/native_weight_programmed_v1/swaps
on the exposed native ramp evaluation cases. Runner compiled successfully.
It replays identical whole orders except one adjacent swap, under the
training-selected fixed order 3 and the original audit. Samples target
shared source/corridor conflicts or a common ramp; far-hours sham swaps
are controls. Log exact zone-hour ENS, direct CO2, cost, realized target
counts, and audit best plan. This is diagnostic, not model latency.
If best tested savings are small, prioritize a new learned decision for
charging storage ahead of imminent deficits, with terminal energy and
service guards, not another ranker on the same operation. Keep no-solver
training/inference, the four metrics, an equal-information physical
baseline, separate HiGHS audit, and fresh extreme validation.

2026-12-04 07:42 UTC: independent seed 871605 runs finished
(24 cases, 181--211 zones; IDs verified against frozen manifest).
subpoint vs refill4: paired -EUR 303032/-1126.78 t direct CO2,
23 wins 1 tie on both, exact zone-hour ENS, +6.848 ms warm
(p90 +13.529 ms, absolute median 535.624 ms). Max audit 5.12e-13.
subblock -EUR 181682/-613.04 t, 22 wins, exact ENS, +6.657 ms
(p90 +15.573). No offline HiGHS comparisons yet on this lot, no
cold runtime claim. Updated LaTeX and notified Theo.
Results: results/native_fixed_substitution_large_v1/paired_test.json.
Then launched the prepared adjacent-swap diagnostic on exposed
development, session 69976. Next inspect summary.json for whether
reordering has enough headroom to train on; do not duplicate this
run or overlap timed runs. Separate offline refs for seed 871605
still pending.

2026-12-04 08:00 UTC: adjacent-swap diagnostic complete.
680 replays (191 shared source/edge, 201 ramp, 288 far-hour
controls) on 24 exposed cases. 11 helpful, two harmful swaps
in the 392 conflicts; all controls equal. Best tested per case:
seven wins, median cost and CO2 changes zero, max saving EUR
6194; exact zone-hour ENS, same realized target counts, max
audit 6.82e-13. No new ranker for this edit family. Draft updated.
See native_weight_programmed_v1/swaps/summary.json.

Started benchmark_native_weight_distill on same disjoint native
24+24 splits, command session 50986; output folder
native_weight_programmed_v1/distill. Teacher is deterministic
order 3 on refill4; target continuous reductions and spill use.
Student raw dispatch uses tree flow routing but does not restore
total balance; record its constraint failures. A separate bounded
student rescales dispatch for hourly energy balance and line
limits, with per-cell ramp headroom. Compare to no correction and
teacher, excluding first JIT-affected latency case when reporting.
No LP/MILP calls or labels; native constraint evaluator only.
Same large independent MILP comparison still pending.

2026-12-04 08:10 UTC: direct distillation finished, no promotion.
24 training scenarios, 24 disjoint previously exposed development.
Independent raw reductions and supplies: 0/24 feasible. After
hourly balancing and common corridor scaling, audits pass, but
all 24 objectives exactly match the pre-correction anchor: 0%
teacher savings captured, exact ENS unchanged. Teacher vs anchor
on this set -EUR 302886/-1330.82 t median. Buffered warm pass
excluding first case: student 10.10 ms vs teacher 1.31 ms;
paired +8.813 ms (p90 +10.405); common anchor/audit excluded.
Outputs native_weight_programmed_v1/distill/summary.json and dev_*.json.
Draft updated. Next action-based distillation: label actual teacher
source-target path quantities, exact conservation per move, first
verify teacher round-trip and compare matched cheap fixed baseline.
Use local conflict-aware scaling rather than a whole-hour factor.
The independent seed-871605 HiGHS reference is still pending.

Balanced path distillation done following direct user request.
24 training and 24 disjoint exposed development natives.
Teacher trace replay identical within tolerance for all 48; candidate
admission and initial cap preserved 96.76% of teacher volume on train.
All student/fixed plans pass, max native residual 6.82e-13, exact same
zone-hour ENS. Both use a ceiling of 256 path proposals; the teacher
has its original target-window budget, so its work ceiling is not
equivalent. Learned quantities recover 94.11% of summed teacher cost
gain, matched fixed path scoring 102.01%, order-only 101.94%.
Learned vs matched fixed: +EUR 24463/+95.525 t direct CO2/+0.822 ms
median warm correction, p90 +EUR 65368/+180.90 t/+1.730 ms. Losing
all 24 on cost and CO2. Order only vs matched fixed: medians zero for
cost and CO2, 2 wins, 5 losses, 17 ties on cost; +0.822 ms median.
No promotion. Paths code/results native_weight_programmed_v1/paths.
Draft updated, user notified. Next isolate offline HiGHS comparisons
for the already frozen independent seed-871605 set, then prioritize
a qualitatively different learned decision (temporal storage and
service) over more ranking/amount shrinkage on this path family.
No pending distillation process.

2026-12-04 12:18 UTC, Windows reconnected. Native residual storage
development replay started in session 49934. Same 24 exposed cases
from native_ramp_v1 test; compare frozen net_point scheduler and
retained hybrid after subpoint, each against its own unchanged
anchor. Compare fixed storage mode up to four edges, current
two-edge rule with idle mode switches, and four-edge analogue.
Track both headline cost and cost excluding ENS penalties. No
LP/MILP calls, labels or reference reads. Audits use original
constraints and objective; correction-stage times are warm, excluding
common anchor and audit. No promotions until result and holdout.
Module benchmark_native_storage_residual.py; output
results/native_storage_residual_v1. The overnight archive sandbox
results are synthetic and not blended with the native study.

First PTY run interrupted while Numba was compiling. Restarted same
checkpointed evaluation without PTY in session 4025; do not duplicate
while it is running. Existing completed per-case output is reused.

2026-12-04 12:30 UTC: native residual storage complete (24 exposed
development cases). With four edges and admissible mode changes,
raw frozen ranker median -585.68 MWh ENS/-EUR 4.852m incl. penalties,
+EUR 55,354 excl., 21 wins, +0.359 ms warm correction. Retained
hybrid median -23.33 MWh ENS/-EUR 164,631 incl., +EUR 1,934 excl.,
14 wins, +0.364 ms, CO2 unchanged. Two edges adds zero service on
all 24 retained plans. Four edges with fixed modes ties median;
8 wins on retained vs zero on raw. No zone-hour ENS increase;
maximum original constraint residual 6.83e-13, objective verified.
No MILP gap or end-to-end cold claim. Native draft updated.
Storage target distillation started on 24 disjoint known train
cases, evaluated on the same 24 exposed development test cases:
rank above 128 zone-hour target budget, compare deterministic
deliverability rank, learned rank and untruncated rule. Session
86883, module benchmark_native_storage_distill, results folder
native_storage_distill_v1. Do not duplicate while running.

2026-12-04 12:40 UTC: native storage target distillation complete
(24 train, 24 separate exposed dev). Both learned and physical
screening recover 100% of service gain; the ceiling 128 never
binds on any dev day. Thus ranking is not tested by this setup.
Same cost, ENS, direct CO2, audits 6.83e-13. Learned added 0.872 ms
warm vs full, fixed 0.835 ms; median incremental learned vs fixed
0.049 ms. No promotion. Draft updated.
Frozen four-edge rule and programmed min/max parity launched in
session 15933 on fresh generator seed 871606, 24 large native
days. No outcome-based selection of recipe. Compare plain rule
against original and fixed ReLU implementations, all audited, plus
seven alternated correction repetitions excluding the first.
Module benchmark_native_storage_programmed, outputs
results/native_storage_programmed_large_v1. No MILP or optimization
labels. No other timing runs while active.

The seed-871606 freeze refused its initial 384 draws: only 23
qualified at the pre-existing absolute threshold. No plan evaluated.
Same seed and thresholds relaunched with 768 candidate draws in
session 45574; generation followed by validation if successful.

2026-12-04 12:50 UTC: frozen seed 871606 native validation completed,
181-211 zones, 24 new generated cases. Same four-edge rule versus
retained hybrid: 15 wins/9 ties, -11.5145 MWh ENS, -EUR 90,031
net incl. penalty and +EUR 1,940.60 excl., direct CO2 unchanged,
+0.16355 ms median warm correction. ReLU arithmetic program has
same move counts in 24/24 cases, max array difference 5.69e-14,
max objective difference EUR 1.87e-9, max audit 4.55e-13, no timing
benefit (+0.000225 ms median). No claim it programs route search
or replaces the hybrid solver. Draft updated; no concurrent timing.
Isolated offline HiGHS 30-second reference batch for seed 871606
launched in session 12060 (4 workers, refs30 checkpoint per case).
No reference or solver during training/inference. Final outputs
test.json and paired_refs.json under native_storage_programmed_large_v1.

2026-12-04 13:00 UTC: completed offline HiGHS@30s for seed 871606;
24/24 incumbents, one certified optimum. Median relative incumbent
gap 52.323% original -> 51.364% storage/programmed (abs denominator);
absolute excess EUR 15.718m, median upper bound on absolute regret
EUR 33.455m. Zero certified within 5%, 21 sign-stable relative
bounds. Storage vs incumbent -261.105 MWh ENS and +45,600.49 t
direct CO2, paired medians. References strictly isolated, draft updated.
Next: native thermal displacement by deferred demand with full rebound
and signed paths up to four edges, fixed thermal commitments and
unchanged zone-hour ENS. On exposed ramp cohort, compare fixed DR
activation, eligible new activation at 2 or 4 edges, and anchor
already containing residual service storage. Session 92103, module
benchmark_native_dr_thermal, results native_dr_thermal_v1. No MILP.

2026-12-04 13:10 UTC: demand-deferral thermal displacement completed on
24 exposed native ramp instances. Fixed DR activation median -EUR 185,
-3.06 t direct CO2, +0.744 ms correction; switch2 -EUR 13,353, -198.87 t,
+16.46 ms; switch4 -EUR 73,667, -996.18 t, +40.85 ms with 20 wins and
four ties. Exact zone-hour ENS, thermal commitments and terminal DR
backlog preserved; maximum audited residual 6.83e-13. The gain comes from
the rule, not learning. Draft updated. Frozen recipe before generating
seed 871607, 768 candidates, same selection policy, no outcome peeking,
results/native_dr_thermal_large_v1. No LP or MILP involved.

2026-12-04 13:20 UTC: frozen seed 871607, 24 generated critical trees
184-212 zones (threshold .45508). Four-edge DR activation saved
median EUR 330,271 and 2,431.68 t direct CO2 vs retained hybrid,
23 wins/one tie, exact zone-hour ENS, +20.98 ms warm correction
(p90 +49.02 ms). Two-edge EUR 102,939 and 579.91 t, +11.26 ms.
Fixed DR modes median EUR 173 and 4.75 t. Max audit 4.55e-13.
No labels/LP/MILP and no reference on this cohort yet. Draft updated.
Next: exact screened implementation, comparing plans and alternating
correction timing. Separate from the distillation step.

13:21 UTC next learning control, before seeing any new results:
record accepted (thermal zone, DR zone, departure, recovery, spill
source, tier, amount) atoms from the teacher on native_ramp dev only.
Train to propose exact atoms from frozen base-plan features; execute
only chosen atoms through the common endpoint clamp (no loop to
find a new source if a proposal fails). Compare learned, identical
candidate budget from direct physical scores, and the full screened
teacher. Reserve native_ramp test for first selection and a fresh seed
for confirmation. Do not equate exact screening with learning or
weight programming; separately program the clipping arithmetic
after measuring the student. Screened replay session 98763.

2026-12-04 13:30 UTC: screened DR plans, gain and move count
exactly identical on 24 exposed and 24 larger replays. Alternating
warm-only correction medians 53.467 -> 4.619 ms exposed and
24.790 -> 2.201 ms large, paired -48.532 and -22.589 ms, p90
-11.927 and -5.021 ms, all faster, audit <=6.83e-13. Draft updated.
Distill explicit accepted atoms next, exact training replay check,
matched 128 proposals and no proposal fallback in the decoder.

2026-12-04 13:40 UTC: distillation on 24 ramp-dev training and 24
disjoint exposed ramp test cases. 128 explicit atoms, no teacher
fallback. Learned vs matched physical: 19 wins/five ties in cost
and CO2, paired median -EUR 22,232/-152.19 t, ENS exact, +0.820 ms.
Learned vs full screened teacher +EUR 33,754/+704.99 t, ENS exact,
+5.893 ms. Missing static candidates approximately 2.2% of teacher
amount on train, not a sufficient explanation for student deficit.
Max audit 6.83e-13. Cached-only Tectonic bundle unavailable; draft
source updated. Fixed ReLU weights next on the feasibility minimums
only, compare paired same checkpoint and fixed proposals.

2026-12-04 13:50 UTC: fixed-weight DR clamp replay, 24 exposed plus 24
larger cases, learned and physical proposals. Same acceptance counts,
max delta 5.69e-14 in plan arrays and EUR 7.28e-12 in savings, max
audit 6.83e-13. No consistent timing benefit. Corrected seconds to ms
in archived timing fields. Draft updated. Launch independent offline
HiGHS@30s four-worker comparison on frozen seed 871607, same cases and
no solver inputs to training or inference. Next learning control after
references: group redundant candidate atoms before ranking, with
conflict-aware budget, and retain an equal-budget nonlearned comparator.

2026-12-04 14:00 UTC: 24/24 valid HiGHS incumbents, 0 optimal,
0 certified within 5% on frozen seed 871607. Median paired percent
excess base 54.3483 -> 54.2207% with four-edge DR, median abs
EUR 21.952m, absolute regret upper bound median EUR 38.711m.
Candidate vs incumbent -919.10 MWh ENS and +40,314.24 t direct CO2.
Same 24, 30 s, four workers, offline only. Draft updated.
Next: a quota-aware 128-atom selector with the pre-existing frozen
student and physical scoring, same candidates and common decoder.
Compare flat and diversified for both, no retraining or teacher
fallback; teacher stays a separate benchmark arm.

2026-12-04 14:10 UTC: diversification on 24 exposed cases. Student vs
flat -EUR 6,944/-102.82 t, 17 cost wins; fixed vs flat -EUR 37,071/
-357.96 t, 19 wins. Student diversified vs fixed diversified +EUR
2,303/+44.44 t/+1.079 ms warm, 3 cost wins. Exact ENS, audit 6.83e-13.
Full teacher still beats both by median cost and correction time.
Draft updated; not promoted. Next audit realized value and overlapping
MWh, separating static optimistic single-family bounds from realized
sequential plans. Omit signed flow and ramp rows from upper bound
because edits can replenish their resources.

2026-12-04 14:20 UTC: four-selection shared-capacity diagnostic,
20 nonempty of 24. Median ratios of min single-family fractional upper
bound to optimistic independent sum: student 50.18 -> 82.48%, physical
7.04 -> 57.75%. Median student excess MWh by thermal 317.23 -> 13.62
and DR tier 634.97 -> 161.34. Realized replay and constraints unchanged;
not a MILP bound. Draft updated. Next compare monotone MW reservations,
student and physical at most 128, to both similarly matched quotas
and full screened rule on exposed development cases. Do not equate
reserved MW with feasible flows; common decoder still checks them.

2026-12-04 14:30 UTC: reservation comparison stopped before producing
a plan because Numba cannot reshape a strided column of thermal
minima. Materialize the column in contiguous storage before reshaping;
the selection and policy are unchanged. Rerun the same 24 cases.

2026-12-04 14:40 UTC: monotone reservation comparison completed on
24 exposed cases. Fixed reservation vs fixed quotas -EUR 18,398,
-69.11 t direct CO2, 17 cost wins; student reservation vs student
quotas -EUR 147, no median CO2 improvement. Learned reservation
vs fixed reservation +EUR 20,491/+187.07 t/+0.982 ms warm, no cost
or CO2 win. Fixed vs full screened teacher +EUR 301 median (p90
+EUR 130,865, seven wins), +246.93 t, +4.124 ms. Exact ENS and
max audit 6.83e-13. Not promoted. Freeze comparison of all five
variants, same student checkpoint and quota 128, seed 871608,
frozen 768 candidates with inherited criticality rule, no outcomes
seen. Do not compare latencies with other sessions running.

2026-12-04 14:50 UTC: frozen seed 871608, 24 trees 181-211 zones.
Learned reservation vs equal-budget physical +EUR 54,641/+278.55
t/+3.505 ms warm, zero cost and carbon wins. Physical reservation
vs full screened teacher +EUR 97,366/+639.49 t/+8.447 ms. ENS exact,
max audit 4.26e-13. Independent result fails advancement. Draft updated.
Next: re-time existing reservoir generation using otherwise spilled
electricity at its original hour. Use four-edge paths at both hours,
preserve reservoir terminal level and prohibit thermal commitment and
ENS changes. Compare delay-only and both directions, on exposed data
over frozen learned pipeline plus fast DR teacher. No LP or MILP.

2026-12-04 15:00 UTC: hydro retime after fast DR, 24 exposed cases.
Delay only median -EUR 541,506/-1,650.49 t and +0.26245 ms warm,
23 wins/one tie, p90 -EUR 44,759/-103.61 t, exact ENS and terminal
storage, thermal U/V unchanged and audit 6.83e-13. Both directions
median 0 EUR vs delay, -47.62 t, +0.024 ms, p90 +EUR 38,456.
Freeze delay as primary, both secondary pre-specified, seed 871609
before scoring. 768 draws and criticality policy unchanged. No solver.

2026-12-04 15:10 UTC: hydro retime validated on seed 871609, 24 new
critical trees 182-210 zones. Primary delay only 22 cost and carbon
wins, two ties, -EUR 155,959/-377.58 t/ENS identical/+0.2256 ms
warm correction. No reservoir terminal or commitment change;
audit 5.69e-13. Both directional secondary -EUR 166,501/-382.51 t
vs base, not selected on held-out data. Draft updated. Next
distill explicit hydro transfer atoms with training-only traces,
matched 128 proposals plus equally diversified physical comparator
and unchanged teacher-free feasibility decoder in both capped arms.

2026-12-04 15:20 UTC: hydro student distilled on 24 ramp-dev cases
and tested on 24 disjoint exposed cases. Equal 128 proposals plus
same diversity and teacher-free arithmetic decoder. Student vs
physical +EUR 87,853/+153.96 t/+0.858 ms, two wins each on cost
and CO2. ENS exact. Physical vs full teacher -EUR 19,021/+213.52
t/+1.834 ms, cost win 14/24. Training moved-water coverage 82.29%;
all training traces reproduce the exact teacher via the decoder
to numerical tolerance; max validated residual 7.96e-13. Draft
updated. Now freeze only ReLU minima for interval and amount;
reuse same predictions, physical selector, route/thermal helpers,
budgets and constraints. Test same proposals, no solver.

2026-12-04 15:30 UTC: fixed hydro arithmetic parity on 48 replay
cases, student exact plan arrays and gains, physical at most
2.85e-14 in plan arrays, same edit counts, no runtime improvement.
Median paired large-case student decoder +0.001900 ms. Draft
updated. Start independent offline HiGHS@30s on seed 871609
to compare hydro delay against retained model with fast DR.
The already fitted student is not using these references.

2026-12-04 15:40 UTC: seed 871609 HiGHS@30s evaluation only,
24/24 valid incumbents, one certified optimum, no plan certified
within 5%. Median incumbent gap 52.4426 -> 51.8981%, absolute
EUR 16.773m and median regret upper bound EUR 34.367m, ENS
-1,284.17 MWh, direct CO2 +41,320.36 t vs incumbents. Draft updated.
Next: residual same-hour water spill into turbine output, one
pass before or after hydro retime, two/four signed edges after,
with entire storage trajectory unchanged. Test actual overlap on
development only, since short-route spill conversion already
runs upstream in retained hybrid.

2026-12-04 15:50 UTC: residual same-hour water conversion on 24
exposed cases. Before hydro delay minus EUR 2,725 and 12.05 t in
paired median, 13 wins; after hydro delay 1 win with two edges
and 5 with four edges, zero median gain, whole reservoir trajectory
and ENS exact, audit 6.83e-13. Not retained. Draft updated.
Next: repeat above-minimum thermal substitution using stranded
electrical spill after both DR and hydro corrections, test 4, 6, 10
edges at the identical 128-target budget and ordering. The extra
four-edge pass controls for effects unrelated to reach; time route
assembly on longer options, reuse existing four-edge precomputation.
No changes to commitments, served load or water levels. No solver.

2026-12-04 16:00 UTC: residual electrical spill after DR/hydro delay,
24 exposed cases, 128 targets. Hop 4/6/10 paired cost medians
-EUR16,805/-121,563/-408,288, direct CO2 -72/-465/-1,613t, ENS
identical. Hop 10 wins all 24, p90 -EUR216,306, +3.435ms warm
including routes. Audit 6.821e-13, commitments and reservoir states
identical. Draft updated. Freeze hop 10 as primary before generating
871610, retain 4/6 as secondary. No model selection or training on
871610. Distill and program only if this survives independent test.

2026-12-04 16:10 UTC: independent seed 871610, 24 generated critical
trees, 182-209 zones. Hop10 reduces cost in 23, ties in one: paired
median -EUR1,189,295, -3,011.57 t direct CO2, identical zonal hourly
ENS, +6.555 ms warm including setup; p90 -EUR370,888, -933.54 t,
+11.624 ms. Max audited residual 6.821e-13. Hop4/hop6 median cost
-EUR31,394/-EUR260,784. Draft updated. Next: distill target-by-hour
decrements from teacher on ramp development only. Same 128 attempts
and ten-edge safety decoder for fitted and physical ranks; teacher
output used only in training. Pair static reach diagnostics on
development; fresh blind validation only once models are frozen.

2026-12-04 16:20 UTC: first surplus distillation, 24 ramp-dev
teacher cases and 24 disjoint exposed test cases. Static cap
covers 93.494% of sequential teacher MW. Learned vs teacher
-EUR125,730/-502.66 t, 15 wins, +1.118 ms warm; learned vs
matching physical score +EUR25,639/+121.36 t/+0.538 ms, 1 cost
win, 0 CO2 wins; fixed vs teacher -EUR155,339/-662.97 t,
16 wins, +0.549 ms. ENS exact, audit 6.821e-13. Further radius
has positive snapshot headroom in 896/5,876 eligible target-hours,
with arithmetic sums 41,349 MWh beyond ten vs 112,749 MWh at ten
(not joint feasible energy). Draft updated. Freeze programmed
variants now: exact ReLU caps with no new training; rank-only hybrid
with learned confidence and full fixed amount; retain both controls
and original teacher. Replay exposed then seed 871611 independently.

2026-12-04 16:33 UTC: per user request, add a matched GNN pilot in
benchmark_native_surplus_gnn.py. Keep the prior frozen MLP pipeline
and shared bounded decoder fixed. Compare two same-hour graph
message steps across physical neighbors, gated by signed residual
line capacity, to a pointwise MLP of comparable parameter count.
Both use identical eight snapshot features, teacher labels and
scenario batches; evaluate full-amount prediction and rank-only
variants against the nonlearned capped-MW score and teacher.
Hold out all generated validation seeds; run development first.
GNN runner waits for WSP timing to finish before training/measurement.

2026-12-04 16:39 UTC: WSP resumed and completed both cohorts. Exact
min-ReLU delta <=2.842e-14 in arrays, no objective benefit. Rank-only
hybrid vs full student -EUR26,518/-91.55t dev, -EUR50,281/-121.65t
on seed 871611; vs physical, median cost tie on both, independent
tail +EUR27,005 and +0.636ms warm. Independent student vs physical
+EUR52,764/+179.76t/+1.065ms, 0 wins. ENS exact, audit 5.116e-13.
Physical vs teacher independent -EUR24,354/-92.90t, 13 wins and
+1.215ms warm. Draft updated. GNN resumed immediately after WSP
completion; no timing overlap; reports pending.

2026-12-04 16:52 UTC: GNN confirmed on 24 development holdout and 24
independent critical trees (871612, 182--212 zones). Full GNN vs matched
MLP paired cost +EUR30,177 dev and +EUR77,496 independent (0 independent
wins), +291t direct CO2 and +1.77ms warm independent. Rank-only GNN
ties rank-only MLP at median; vs fixed physical +EUR5,389/+53t/+2.30ms.
ENS identical, maximum audit 6.821e-13. Draft updated; no GNN retained.
Next compare 10, 14 and 18 edges at the same target budget on exposed
development only, then freeze a useful variant before independent replay.

2026-12-04 17:00 UTC: same 128-target budget, same order and physics in
24 exposed cases. 14 vs 10 edges: -EUR94,981/-364.73t/+0.706ms.
18 vs 10: -EUR149,939/-436.42t/+1.225ms, 23 wins and one tie,
paired cost p90 -EUR53,250. 18 vs 14: -EUR17,722/-62.64t/+0.474ms.
ENS unchanged, maximum constraint residual 6.821e-13. Compare both
frozen alternatives to 10 on the independent critical pool 871613.

2026-12-04 17:10 UTC: 871613 independent 182--210 zones, 24 trees. 14 vs 10: -EUR24,780/-73.70t, 16 wins/8 ties, ENS exact, +1.940ms warm. 18 vs 14: cost, CO2 and ENS tie on every case, +1.863ms warm. Audit 4.55e-13. Retain 14, document validation in draft, and pair frozen plans to offline 30s HiGHS certificates.

2026-12-04 17:20 UTC: 871613 offline comparison, 24 feasible incumbents,
one optimal, zero certified within 5%. 14-edge vs 30s HiGHS:
+21.524% median using abs(incumbent) denominator; +EUR12.138m,
-2135.88 MWh ENS and +37558.95 t direct CO2. Median gap excluding
ENS penalties is +EUR28.199m. Trade coefficients are symmetric and
constant within each scenario (0.9 x scenario price cap), range
EUR657--2606/MWh on this cohort, median EUR1581. Reprice both fixed
plans at EUR100/MWh (no reoptimization): +EUR5.749m median net,
+EUR26.271m excluding ENS penalties. This is price sensitivity of
existing schedules, not a rerun of the decision policies.
Hourly forensic analysis and matched ENS/thermal commitment post-hoc
counterfactuals started; outputs separate from all training data.

2026-12-04 17:23 UTC: HiGHS forensic study completed. 24 schedule replays reconcile
against original Pyomo objective. Paired medians overgen +EUR13.805m,
fuel +EUR8.863m, exports +EUR1.342m, starts +EUR54,398.
Cases large_013 (186 zones, reproduced 30s incumbent, near-identical
exports, overgen 120996 vs 23 MWh), large_004 (210 zones, archived
optimum and both ENS zero, +EUR33.169m overgen; rerun incumbent worse),
large_023 (198 zones, extra 5849 MWh exported by archived HiGHS;
same zone-hour ENS and thermal commitment gives -EUR2.133m in offline
60s case; freed-commitment solve gave a worse time-limited incumbent).
Forensics stored by UUID, including rerun incumbent and archived reference.
Next: test cheaper renewable curtailment as a service-preserving
correction for already disposed overgeneration, same zone versus routed.

2026-12-04 17:30 UTC: audited development replay of spill recut against
the frozen learned/hybrid plan with 14-edge thermal substitution. Local
curtailment improves 6/24 but zero median. Routed curtailment improves
24/24, paired median -EUR3.369m, p90 -EUR0.497m, +3.339ms warm
correction-only (reuses already-built routes), unchanged pointwise
ENS, thermal trajectories, direct CO2 and water inventories. Maximum
residual 6.821e-13. Rule is frozen for independent 871614 replay.
Next after validation: distill the profitable source/sink and quantity
under a fixed candidate cap; compare to matched physics score and
program the analytically exact safe quantity. Keep distinct the
quantity clamp and the multi-route allocation.

2026-12-04 17:40 UTC: frozen native spill recut 871614 validated on 24
new critical transport trees (181--208 zones). Paired median -EUR15.345m,
p90 -EUR3.957m, 24/24 wins against the frozen 14-edge learned/hybrid plan;
local-only -EUR380 median; zero pointwise ENS or direct CO2 change.
Warm correction-only median 6.462ms p90 8.502ms with routes reused;
max audit 4.832e-13. No paired HiGHS on this cohort yet. Benchmark cost
improvement reflects swapping overgeneration disposal for lower-valued
renewable curtailment, not lower thermal production. Draft updated.
Next run (launched): benchmark_native_spill_recut_distill; sink-hour
targets from rule only, cap 512, matched physical rank and amount,
rank-only ablation, exact programmed clamp with zero bias. The common
feasible route decoder remains explicit; neither student uses teacher
at inference or any HiGHS output. Train on ramp_v1/dev, evaluate on
disjoint ramp_v1/test first, then new generated critical cases.


2026-12-04 17:48 UTC: completed spill recut distillation training on 24
ramp_v1/dev (35,097 rows, all teacher movement within static support),
then replayed the fixed student on 24 distinct ramp_v1/test exposed
development cases. Same 512-proposal cap: full student vs physical
+EUR1.124m median, +EUR7.533m p90, no wins, +0.251ms paired median
warm correction. Rank only +EUR0.196m median, six wins, +0.323ms.
Teacher vs base -EUR3.369m, physical vs base -EUR3.292m, full student
vs base -EUR1.826m. Exact programmed clamp reproduces arrays to 8.53e-14;
maximum original constraint/objective audit residual 6.821e-13.
Same pointwise ENS and direct CO2. Teacher correction is faster and
cheaper at medians than capped physical in these replays. Next: use a
fresh frozen extreme cohort for the fixed arms; no tuning on that cohort.


2026-12-04 17:50 UTC: blind distillation replay on 24 new critical
trees, 184--209 zones, seed 871615, running with frozen checkpoint.
Prepared benchmark_native_spill_tree.py for the next physical test:
two tree sweeps to allocate the existing surplus into renewable
curtailment, checked against an independent directed min-cut recurrence.
Code syntax checked only; benchmark not started to avoid interfering
with the ongoing warm timings. First test on ramp_v1/test and replay
871613 for an offline comparison to already archived HiGHS runs.

2026-12-04 18:00 UTC: blind 871615 replay completed, 24 critical
184--209-zone trees. Full distill vs capped physical +EUR5.469m
median / p90 +EUR11.957m / 0 wins; rank-only +EUR3.517m / 0 wins.
Teacher vs base -EUR8.998m; capped physical -EUR7.897m; full student
-EUR3.011m. Teacher beats capped physical on all 24 at paired median
-EUR0.702m and -2.693ms correction-only. ENS and direct CO2 unchanged.
Fixed minimum alone reproduces arrays within 1.14e-13, no objective or
robust latency benefit. Draft updated. At Theo's request, launched a
genuinely topology-driven fixed affine/ReLU allocation, replacing
pair scan by two sweeps for this correction. Keep greedy as control,
same graph circuit with ordinary min/clamp as identity control,
proportional rule and independent cut as certificates. No optimization
solver in this path. The full upstream hybrid plan stays frozen.


2026-12-04 18:04 UTC: fixed-weight graph circuit matched greedy net
cost, direct CO2 and ENS on all 24 development replays, -1.634ms
paired warm correction median, p90 -1.004ms, 24 faster. Schedule
construction included. Fixed affine/ReLU vs ordinary min/clamp
max output-array difference 7.11e-14; independent directed min-cut
difference <=3.64e-11 MWh; original model max audit 6.821e-13.
Different feasible line flows may attain the same residual objective.
Replay on 871613 underway, to pair with existing 30s references.

2026-12-04 18:10 UTC: programmed tree recut on 24 exposed 871613
critical 182--210-zone trees: objective, ENS and direct CO2 equal to
greedy within tolerance; max graph weights parity 1.14e-13 and
cut error 5.82e-11 MWh. Warm correction 4.446ms greedy vs 0.264ms
programmed (paired -4.089ms, 24/24 faster); ordinary graph 0.255ms.
Cost -EUR13.291m paired vs uncorrected baseline; signed median gap
to archived 30s incumbent +21.524% to -4.556%, 24 exact UUID/path
matches, one reference proven optimal, one corrected case certified
within 5%, median regret upper bound EUR18.856m. Against same
incumbents, +37559t direct CO2 and -2136 MWh ENS unchanged.
Next test: identical extra thermal correction downstream of each
routing variant and an uncorrected control, to test whether changed
margins produce genuine cost/CO2 benefits. No ref labels or solves.


2026-12-04 18:20 UTC: downstream thermal replay initially stopped
before computing any case (missing get_models import). Fixed and
restarted, with output and deterministic controls otherwise unchanged.
First five audit-passing cases persisted; do not infer cohort medians
before the summary completes. Check end-to-end timing separately
from warm correction timings, without a concurrent experiment.

2026-12-04 18:25 UTC: six-family comparison initiated in
benchmark_native_six_families.py; all 600 corrected operational-exit
cases, fixed weights and verified identities. Archive retrieval uses
repetition 0 and deadline 120s for HiGHS, RH-MO+LP, Pipeline and JEPA;
common reference is corrected HiGHS at 600s, not necessarily
optimal. Direct CO2 computed from thermal dispatch with same native
factor; warm local return clock vs archived preloaded worker process
exit marked explicitly. Summary plot and paired CSV to be delivered
when complete, follow-up saved at 10-min cadence.
Separately: carbon tree variants implemented, syntax checked only;
do not launch timed tests against the live cohort run. Control:
identical downstream thermal rule with pre-rerouting variants.

2026-12-04 18:28 UTC: six-family optimized lookup (compute the campaign
hash once) is running, session records persisted. Initial full traversal
of schedule was stopped before scoring any case. First 92 cases
returned audited plans; no preliminary ranking promoted. Pending:
600-case summaries, fit/pair checks, render and deliver chart; then
run the new carbon architecture smoke with no concurrent timings.

2026-12-04 18:34 UTC: six-family comparison completed and PNG plus
paired CSV delivered. 600/600 new valid, 567 ENS <0.001 MWh;
383/600 long references proven optimal. Median reference gaps:
Low 1.29%, Medium 21.20%, High 60.33%, Battery-VRE 6.94%,
Network operator 37.09%, Mathematician 64.16%. Warm end-to-validated
plan medians 0.02--0.13s, not identical to archived worker exit.
High paired to 120s HiGHS +54,008t direct CO2, median ENS diff zero;
Mathematician +76,728t direct CO2 and -513 MWh ENS median paired.
CSV preserves pair support; plot conditional medians, labeled.
Launched native carbon tree development benchmark after timings ended.

2026-12-04 18:40 UTC: carbon tree development (24 cases). Compared
against existing graph+sub+graph, the deterministic ramp-minorant
before first recut saves EUR144,471 and 847.37t direct CO2 at paired
medians, 22 cost wins and 21 emissions wins, unchanged pointwise
ENS, -0.135ms median warm correction. Versus graph only: EUR231,503
and 1,137.76t savings, +0.116ms. Global majorant with bisection yields
zero median vs graph only. Current architecture uses constructive
hourly receipts then min-plus ramp envelope, with interval
reconstruction. No solver or labels. Frozen fresh 871616 replay
launched; next test rule distillation vs matched physical and direct
weights, only after this measured run.

2026-12-04 18:50 UTC: carbon tree frozen replay 871616, 24 new
critical trees 180--211 zones. Minorant first vs existing: median
cost and direct CO2 tied, 10 better, 13 tied, 1 worse (EUR2,641 and 11.26t), ENS unchanged, +0.0236ms paired warm median.
Both vs graph-only EUR48,325 and 196.93t median savings. Majorant
still negligible. Added cold-rule candidate prescreen_first,
taking a ramp envelope before allocating hourly receipts and
another after routing; same decoder and tariff, no labels.
Development run underway; retain strong equivalent-control
comparisons. For any useful thermal allocation variant, distill
a branch or recipient ordering at a matched proposal budget.

2026-12-04 18:55 UTC: day-ahead anticipation test requested and
launched (benchmark_native_anticipation.py). Start from frozen
learned base signals. Compare a physical full-day chooser to
an MLP chooser for one of nine ex-ante thermal no-start masks;
unchanged decoder, sorted menu, full 24-h local and neighboring
forecast features, one candidate evaluation or abstention, same
pointwise ENS / cost / CO2 safety fallback. Training labels are
scores of native arithmetic candidates only, no solver. First
pilot isolates the early commitment stage plus fixed graph
correction; do not treat as full-hybrid benchmark reproduction.
Train ramp_v1/dev, inspect on distinct ramp_v1/test, then use new
critical holdout only if warranted. Previous residual prescreen
had identical median cost, CO2 and ENS to minorant_first in dev.

2026-12-04 18:59 UTC: anticipatory pilot dev replay completed,
trained on 24 separate development scenarios (six with any safe
positive candidate). On 24 test development scenarios: learned
vs physical 1 cost win, 1 loss, 22 ties; each improved two
starting plans. Median ENS, direct CO2 and cost differences
zero; learned +0.405ms warm intervention, max audit 4.12e-13.
Shared one decoded proposal plus baseline acceptance. Early stage
is separate from full native cascade; objective scores and no
HiGHS labels. Next: compare per-unit contiguous shutdown
contracts, same 24-hour inputs and eight proposal evaluations,
delineate learned ranking vs deterministic and diagnostic oracle.

2026-12-04 19:02 UTC: localized day-ahead pilot complete. 24
train, 1,344 native labels, 253 positive; 24 disjoint replay.
Same eight decoded shutdown proposals per arm. Learned vs
base -EUR527,576/-1,980t/ENS unchanged/+28.980ms, 24 wins;
physical vs base -EUR436,829/-1,943t/ENS unchanged/+29.659ms,
22 wins. Paired learned vs physical -EUR6511 / -34.56t /
+0.246ms median; cost 12 wins / 8 losses / 4 ties, p90 +EUR134001.
Native audit max 4.12e-13. Distinct from full corrected hybrid.
Fresh 871617 critical replay launched with frozen checkpoint.

2026-12-04 19:10 UTC: localized day-ahead frozen comparison 871617
24 critical 192--210 zones. Learned vs physical 8 proposals each:
-EUR160,663/-765.09t/ENS exact/-0.521ms median paired;
16 cost wins, 4 losses, 4 ties, p90 cost +EUR65,300.
Learned vs early base -EUR754,992, -2810.78t, +43.466ms,
22 wins. Max original model residual 4.55e-13. This isolates only
the early stage and final recut. Launched benchmark_native_anticipation_e2e
with the same checkpoint and cases, unchanged common downstream tail
and original-static identity check, final safety acceptance, and
wall time from inputs through full policy. This is a rollout
evaluation on already exposed cases; no retuning.

2026-12-04 19:20 UTC: full hybrid replay on same exposed 871617.
Baseline reproduced across complete arrays. Learned vs physical
median -EUR4,170, zero direct CO2 and ENS, 12 wins / 3 losses /
9 ties. Learned vs unchanged hybrid median -EUR45,698, -15.44t,
unchanged ENS, +87.029ms paired full warm time, 14 cost wins.
Join by UUID and exact path, retention.json: median pair-level
erosion through common tail plus final fallback EUR65,906 and
395.47t; five early wins did not stay ahead; no stage causation
assigned. Final-objective target training launched on the exact
same development candidate samples, then two serialized disjoint
dev replays (new final labels vs old early labels). Same
architecture, feature scaling, seed, eight proposals, and same
existing selection among the candidates. Final-label head changes
the shortlist but the eight decoded candidates still pick the
best early outcome for the one shared full-tail trial. If this
masks gains, add explicit matched test ranking early-valid
candidates after both early/final targets, on development only.

## End-to-end anticipation targets (development, 24 cases)
On the same sampled menu of 1,344 candidate interventions across 24 development
scenarios, 253 passed the early improvement gate, but only 142 remained positive
and safe at final replay. Same MLP and shortlist of eight; the cheapest safe early
candidate is passed through the full downstream chain. Paired final-target versus
early-target cost: 9 wins, 9 losses, 6 ties, zero median; direct CO2: 7 wins, 10
losses, 7 ties, zero median; no change in ENS; warm median +0.26 ms.
Relative to the physical shortlist, respective paired median savings were EUR
4,416 and EUR 23,951. These are development results, not held-out estimates.
The next matched 2x2 varies shortlist training target and final selection score.

## Learned final choice (development 2x2)
With the same eight candidates and one full replay per arm, tested the highest
model score among early-safe candidates versus lowest immediate cost. On 24
development cases paired cost was 7 wins, 9 losses, 8 ties for the final target,
and 6/7/11 for the early target. Switching target and chooser together versus
early/early gives 9/9/6, zero median and unchanged ENS. Raw arm data and
paired_dev_selection.json are in native_anticipation_e2e_v1. Next: replay all
early-safe candidates within each eight-candidate menu in both arms to diagnose
selection headroom, with equal caps and actual warm timing.

## Replaying eligible candidates (development, 24 cases)
Replay all early-safe candidates from each eight-candidate shortlist, then
choose the lowest-cost final safe plan or baseline. At the same upper cap,
realized replays vary by shortlist. Final-target learned versus physical:
paired median -EUR 158,995, -613.68 t direct CO2, no ENS change, +78.35 ms warm
(p90 +169.03 ms), 19/3/2 cost, 19/2/3 direct CO2. Early-target versus matched
physical: -EUR 98,222, -510.48 t, no ENS change, +65.79 ms warm, 21/1/2 cost.
No target is selected on blind cases; replay2 tests a cap of two downstream
checks while holding the cap of eight initial candidates fixed.

## Two complete replays (development, 24 cases)
Replays cheapest early candidate and highest-score remaining early-safe candidate,
selecting a cheaper final plan only when baseline-safe. Same caps in both arms.
The early-target model vs physical: median -EUR 56,404, -354.35 t direct CO2,
unchanged ENS, +1.18 ms warm (p90 +49.80 ms), cost 18/0/6. Compared with the
unchanged hybrid: -EUR 98,222 and +106.42 ms. The final-target model vs physical:
-EUR 50,254, -288.96 t, unchanged ENS, +20.43 ms, cost 18/2/4. The early-target
variant was frozen before scoring generated critical cohort 871618.

### Frozen critical cohort 871618: sampling rule
Generated 768 native transport trees at seed 871618, keeping cases
at or above max(0.45508, pool 90th percentile) = 0.45508;
52 eligible. Selected 24 by deterministic ascending SHA-256
of the scenario UUID, not by highest score. Selected scores ranged from
0.45520 to 0.48580.
The original pool of 384 yielded 22 eligible cases; enlarged before scoring.

## Two complete replays (held-out critical 871618)
Frozen early-target weights, 24 new trees (182--213 zones). Versus matched
physical shortlist: paired median -EUR 3,462, zero direct CO2 and ENS, +4.79 ms
warm; cost wins/losses/ties 13/6/5; signed cost p90 +EUR 77,796 and latency
p90 +159.43 ms. Direct CO2 improves 11, worsens six, and ties seven; ENS
improves one and ties 23. Versus unchanged hybrid: -EUR 168,583, -611.39 t,
zero median ENS, +148.43 ms; cost 20/0/4. Max audit 4.83e-13. Thus gain over
matched physical weakens substantially at scale. Offline HiGHS replay launched
on the exact same frozen cases, distinct from training and inference.

### Offline HiGHS comparisons on cohort 871618
Exact UUID and path matched: 24 of 24 feasible 30 s incumbents, no certified
optimum. Median signed gaps (absolute incumbent denominator) unchanged hybrid
+9.136%, physical +9.132%, learned +8.902%; learned +EUR 2.191m, -864.53 MWh
unserved and +28,497 t direct CO2 vs incumbent. Median absolute regret upper
bound EUR 15.607m. Among 19 cases where a relative certificate was defined,
none certified within 5%. Reference only, not evaluated inside any policy.
Next: exact fixed-weight overlap/physical score primitive plus learned ranking,
against both original learned and programmed-only arms on development.

### Programmed overlap and affine physical score
Fixed ReLU weights implement max(0,min(a,b)); a fixed affine readout implements
the four physical score terms. No fit or gradients. In all 24 development
cases the programmed-only and programmed-plus-learned arms match their respective
controls in cost, ENS, direct CO2 and on-hours. No policy improvement from this
exact substitution. Warm paired medians were +22.07 ms and +6.45 ms, respectively.
The candidate loop, sort, dispatch and fallback remain external; the batched
version is the next test.

### Batched programmed feature computation
Development: paired warm medians -27.38 ms for programmed physical vs
original physical and -26.31 ms for programmed learned vs original learned;
20/24 and 18/24 faster, with positive signed latency p90 (+21.03 and +32.79 ms).
Cost, ENS, direct CO2 and on-hours remain identical. This comparison combines
vectorization with programming; no attribution to weights alone. Next run adds
both vectorized plain-arithmetic arms and rotates the timing order across cases.

### Batched plain arithmetic control
24 development cases, matched and rotated across six ranking arms. Plain
batching preserved costs, ENS, direct CO2 and on-hours, saving median 19.24 ms
for the physical arm and 13.34 ms for the learned arm vs loops. At matched
batch organization, programmed weights added 2.42 ms physical and 2.57 ms
learned in paired median, without altering operating metrics. Retain the plain
batch version. Next: a third complete replay preferentially outside the two
chosen group-hour windows; compared at matched two/three caps for both rankers.

### Third full replay, diversified
On the 24 development cases, the first two full checks and the no-op remain
available; the third prefers a nonoverlapping unit-hour window. At the same
eight candidate screening cap, the third check lowered cost on 6/24 learned
cases and direct CO2 on 5/24, with no regressions in these metrics and no
change in ENS. Median paired cost and carbon changes were zero, while warm
end-to-end time increased 35.80 ms (signed p90 +143.89 ms). The physical
ranker gained on 0/24 and added 22.82 ms in median. Maximum audit residual
was 6.83e-13. On this development set, the two-check model already beat
the two-check physical comparator by median EUR 56,404 and 354 t direct
CO2, with no ENS change; this is not a new held-out result. Retain two as
default rather than increasing the cap for all cases. Next test: at a
matched eight early/two full check cap, allow a coordinated local pair of
unit-hour changes instead of using an extra full replay on single changes.

### Disjoint shutdown pairs at matched budgets
The 24 development cases compared eight single probes with six single probes
and up to two pair probes (unused slots revert to singles), both capped at
two complete verifications. Candidate pairs use different zones and disjoint
time windows, constructed only from safe, individually profitable probes.
The learned ranker generated two pair probes on one case and chose no pair.
Its outcomes were identical to the single-only learned arm in all 24 cases.
The physical variant generated pairs on three cases, selected a pair on
two, and improved one cost and one CO2 outcome relative to its single-only
control, with zero median change. ENS was unchanged throughout. Do not
attribute nominal warm timing differences to a learned pair policy when
the ranking and outcomes hardly changed. This is a coverage failure,
not a definitive test of coupled decisions. Next: diversify the initial
shortlist before the fixed eight probes, and measure distinct zone/window
coverage, feasible changes, cost, service, direct CO2 and latency.

### Overlap-diverse early shortlist
On 24 development cases, suppressing overlapping same-zone windows before
the same eight probes and two full replays raised the physical ranking's
coverage by a median 3 zones and 22.5 zone-hours. Five costs improved and
three worsened; no median cost, direct CO2 or ENS change. For learned
ranking, coverage increased only on 10/24 with zero median change, no cost
wins, one cost and CO2 regression, and unchanged ENS. Do not retain this
filter by default. Keep the two-check model and shift effort from candidate
ordering to the residual continuous dispatch and carbon gap.

### Cost decomposition on frozen two-check cohort 871618
Exact replay of the learned winner on all 24 cases reproduced the archived
cost to EUR 0.0001, and the original Pyomo objective decomposed exactly.
Relative to existing 30-second HiGHS incumbents, paired median cost
difference was EUR 2.191m, or EUR 12.617m excluding ENS penalties. Separate
component medians (not additive) were thermal fuel +EUR 6.257m, missed
export revenue +EUR 4.458m, ENS penalties -EUR 7.999m, renewable curtailment
+EUR 0.315m, starts +EUR 0.019m, and overgeneration disposal essentially
zero. Median direct emissions difference was +28,497 t; paired thermal
energy +39.58 GWh, wind and solar generation combined -51.31 GWh and
exports -2.71 GWh, comparing same scenario and time-step. These are
descriptive differences versus feasible incumbents, not a holding-service
counterfactual or an optimum. Prioritize using otherwise-curtailed
renewables across hours to displace thermal rather than another ranking
iteration. Keep terminal SOC and service fixed and require exact audit.

### Use curtailed renewables via storage to displace afternoon thermal
Matched 24 development scenarios on the frozen learned two-check winner.
A two-leg exchange (up to four lines each) charges from otherwise curtailed
wind/solar and later discharges to reduce ramp-feasible thermal output.
Thermal commitments, ENS, and terminal storage states stay identical.
Allowing an idle storage period to select charge/discharge mode gave
median savings EUR 12,671 and 238.76 t direct CO2, both improving 18/24
with no regressions. The locked-mode variant saved EUR 2,923 and 72.19 t
on 16/24. Incremental warm correction costs were 11.45 and 3.95 ms
respectively (not total inference timing). All audits passed; max
residual 6.83e-13. Next: distill target ranking into the network and
compare with physical ranking at the same target cap and decoder.

### Distilled target ranking for storage-to-thermal
Trained a 10-24-12-1 scorer on 3,264 feasible rule labels (545 positive)
from 24 distinct training cases, not solver outputs. In 24 development
tests, the student and physics ranker shared the exact transfer decoder
and 48-target cap. Student cost wins/losses/ties: 8/4/12, zero median and
signed p90 +EUR 2,957; direct CO2: 7/5/12, zero median and p90 +132 t.
ENS unchanged. The full rule never lost to either capped ranker; the
student gave up EUR 392 at the median and EUR 29,480 at the p90, saving
2.60 ms warm only at the correction stage. Fixed affine/ReLU weights
exactly reproduced the limiting-capacity minimum and did not change
operating outcomes; route construction, scheduling and audits were
not compiled into weights. Keep the full rule as the baseline.

### Frozen storage-to-thermal, seed 871619
Independent 24 critical cases, 182-210 zones, sampled by UUID hash from
a pool of 768 and cutoff 0.45508. Full rule, baseline and both target
rankers frozen before evaluation, no solver inputs or labels.
Full correction: EUR 28,426 and 374.96 t direct CO2 lower in paired
median, with 18 wins and no losses on either metric; ENS unchanged,
max audit residual 4.55e-13, +9.67 ms warm correction timing. At cap
48, the student lost 10 costs and won four vs physical, with zero
median and signed p90 +EUR 20,884 (CO2 p90 +367 t). The full rule never
lost on cost or CO2 to either capped arm, nor was slower at the paired
median. Exact programmed minimum again had no effect on metrics.
Retain the full rule, not the student. Offline references are separate.

### Offline HiGHS comparisons on 871619
All 24 matched reference runs returned an incumbent at 30 s; none was
certified optimal. Full storage arm signed median gap -19.10% using
absolute incumbent cost as denominator (base -19.00%). Full arm served
2,457 MWh more and emitted 44,556 t more direct CO2 in paired median.
Excluding ENS penalties, all 24 full plans cost more than the incumbents
and the median difference was EUR 15.93m. No feasible plan is certified
within 5%; only 16 sign-stable relative bounds were available. The
absolute regret upper bound has median EUR 20.67m. Do not equate wins
against short-budget, often negative-net-cost incumbents to optimality.

### Exact source-availability screen for storage transfers
The storage correction only consumes spill and never creates it. A
static same-route availability flag safely prunes charge windows
without sufficient supply; it does not prune using initial flows
that can change. On the 24 critical holdout inputs, all schedules,
flows, costs and moves were bit-identical. With matched warm timing
including route assembly, medians 10.11 vs 9.25 ms, paired -1.01 ms,
signed p90 +1.11 ms, 17/24 faster. Incremental stage only.

### Export directly or after storage
On 24 development inputs following the full thermal-storage correction,
direct export of remaining spilled energy improved no cases. Adding a
four-link charge leg and discharge leg for later export improved costs
on two cases only (EUR 334,971 and 52,391), median zero, unchanged ENS
and direct CO2, added 3.47 ms at the warm correction stage. All audits
passed. Not retained. Test wider spatial reach for thermal substitution
on the same inputs, including a staged warm-start pass that keeps the
four-link reduction.

### Wider spatial reach for thermal substitution via storage
On the same 24 development cases, eight lines per leg from the base
won 18 costs and lost one relative to four lines; paired median
EUR -17,191 and -243.76 t direct CO2, unchanged ENS, +10.97 ms warm
incremental time. A staged pass preserves the four-line plan, then
uses residual opportunities at eight lines. It improved both cost
and carbon on 19 cases with no regressions: median EUR -18,361 and
-263.53 t, same service and terminal storage, +15.76 ms warm (p90
+54.61 ms). Audit max 6.83e-13. Freeze both eight-line strategies
for comparison on a new unseen critical cohort.

### Wider storage paths on frozen 871620 critical cases
24 independent networks, 181--212 zones from pool 768, cutoff 0.45508.
Eight-line from base vs four-line: EUR -10,100 and -462 t direct CO2
in paired medians; 19 cost wins, 1 regression; +5.87 ms warm. Staged
four then eight: EUR -11,641 and -490 t, 19 wins and no regressions,
unchanged service, thermal commitments and terminal storage states.
Warm correction added 15.37 ms paired median, +52.86 ms signed p90.
Audit residual <=4.84e-13. Retain staged as a quality variant, not
an unqualified Pareto improvement. Next remove repeated path setup
without changing either pass or its order.

### Exact reuse of paths between storage passes, cohort 871620
Construct the eight-line route bank once; derive the four-line ordered
view from path lengths, not from flow. On 24 cases, each stage and
move count, all arrays, line flows and cost were bit-identical.
Warm correction median 26.69 -> 17.39 ms, paired median -7.51 ms,
signed p90 -2.95 ms, 23/24 faster. Stage-only, no change to dispatch.

### Fixed-service, fixed-binary diagnostic on six 871620 critical cases
Isolated offline LP diagnostics on first six hash-ordered scenarios,
with no plan exports or labels used by the policy. All cases held
zonal hourly ENS, every binary and terminal physical states fixed.
All 18 subproblems solved to conditional optimum. Rebalancing
thermal and renewable dispatch and internal flows alone saved
EUR 18,608 median. Also releasing continuous nuclear, storage,
hydro and demand response power with the same market position
saved EUR 1.785m median (range 0.635m--4.446m). Releasing market
quantities within fixed market modes added no gain on these six.
Median component reductions in the flexibility run, which do not
sum to the median total: battery cycling EUR 738,631, thermal fuel
EUR 269,966, demand response EUR 226,518. The medians describe a
conditional six-case diagnostic, not unconditional optimality.
Next test: use physical moves to cancel unnecessary charge/discharge
without harming service or changing terminal states.

### Remove unnecessary storage cycles
On top of the staged storage baseline, cancel earlier charging and
later discharging in efficiency- and retention-adjusted proportion.
Earlier supply is reduced; later curtailed renewable power replaces the
discharge. Both legs honor signed line limits, inventory never goes
negative, terminal state, modes, commitment and hourly zonal ENS
are preserved. No LP is used for this correction.
24/24 development costs improve. Renewable-only case saves EUR 363,067
and reduces battery/pumped throughput 5.35 GWh at paired medians,
with no effect on direct CO2 or service, +6.36 ms warm stage.
Allowing earlier thermal reduction adds gains on five cases without
changing the median. Exact audits pass, residual <=6.83e-13.
Frozen confirmation seed 871621 launched; compare against the same
staged baseline, not a weaker network.

### Frozen cycle cancellation on 871621 critical holdout
24 unseen critical networks, 179--210 zones from pool 768 at cutoff
0.45508, staged storage baseline. Renewable-only cancellation lowered
cost on 24/24 cases by EUR 418,224 in paired median, with 4.579 GWh
less throughput. No change in direct CO2, hourly zonal ENS, terminal
storage or commitments. Added 7.84 ms warm stage median, p90 12.19.
Allowing early thermal reduction won 11 cases against renewable-only
on cost and direct CO2, no metric regressions except one minor
throughput increase; both median effects zero. Maximum audit
4.55e-13. This validates a physical correction, not a learned gain.

### Cycle cancellation: learning and fixed-weight controls at 16 zones
Trained a scorer on 453 rule examples from 24 separate training cases;
450 had positive measured savings. Same 16-zone cap, feature bank and
arithmetic feasibility decoder for learned and physical scores.
On 24 development comparisons the student had zero cost wins and 11
losses, 13 ties; signed cost p90 +EUR 52,314, zero median and unchanged
ENS/direct CO2. The uncapped physical rule dominated both capped
rankers on cost; the student gave up EUR 8,098 med and 254,152 p90
to save only 0.64 ms med of correction time. Fixed affine/ReLU
minimum preserved the student outcomes; its physical ranking changed
one case (EUR +1,000), so mathematical equivalence of a primitive did
not make its floating-point use in a hard shortlist bit-invariant.
Do not retain either capped learned/programmed branch.

### Discharge-before-charge cancellation
At fixed storage modes and terminal state, allowing the opposite
time order removes an early discharge and a later charge using stored
energy headroom instead of minimum inventory. On the 24 development
cases, reverse-only was worse on all 24 costs than forward-only.
Appending reverse after forward saved a further EUR 4,101 paired
median on 18 cases, no regressions; storage throughput -48.49 MWh,
constant ENS/CO2/commitment/final SOC, +0.674 ms warm stage.
The modest add-on is developmental. Test the larger unused
demand-response opportunity identified by the conditional diagnostic.

### Cancel unnecessary demand deferrals
Preserve deferral activation binaries, at least 0.1 MW for active
slots, ramps, recovery availability, zonal hourly ENS and terminal
rebound. Use otherwise spilled power earlier, reduce recovery and
its supply later, remove the highest-cost DR blocks first. On 24
development cases above the retained storage cycle cancellation,
renewable-only improved 19 with no regressions: EUR 152,835 savings
and 555 MWh less deferred load in paired median, same ENS/direct
CO2, +2.89 ms warm. Allowing thermal reduction later made five
additional cost and direct CO2 improvements with zero median
effect. Audit max 6.83e-13. Validate on a fresh critical cohort.

### Frozen demand-deferral cancellation on 871622
24 critical networks 181--210 zones from pool 768 at cutoff .45508.
Renewable-only correction above staged storage and cycle cancellation
saved EUR 364,868 and reduced deferral by 1.115 GWh at paired medians
on 18/24 cases without cost regressions. Direct CO2 and ENS identical,
+7.25 ms median warm stage. The mixed arm won five additional costs
and direct CO2 comparisons versus renewable-only without regressions,
zero median incremental effect, audit max 4.55e-13.
Same-instance cumulative mixed pipeline versus original two-check
plan before the three physical additions: EUR -1,138,668 and
-821 t direct CO2 paired medians, 24/24 lower costs, 19/24 lower
emissions, unchanged ENS. These are improvements over the frozen
hybrid, not proof versus a MILP optimum. Separate 30 s references
being run on the identical frozen cases.

### Offline HiGHS comparisons on 871622
All 24 exact scenario paths matched HiGHS 30-second references; one
was proven optimal. Original two-check signed median cost gap +4.236%,
staged thermal substitution +4.236%, after cycle cancellation +3.826%,
after mixed DR cancellation +3.304% (denominator absolute incumbent).
13/24 full plans within 5% of the incumbent, zero within 5% certified
against optimum; sole optimal reference was +16.62%. The median
absolute regret upper bound was EUR 19.79m. Full relative to incumbents:
EUR +1.249m net, +11.913m excluding ENS penalties, -1,094 MWh ENS
and +37,737 t direct CO2 in paired medians. These references remain
offline; no start/stop criterion met.

### Learned targeting for demand-deferral cancellation
Training used only rule savings from 289 zone examples (278 positive)
on 24 disjoint cases. At the same twelve-zone cap and feasibility
decoder, the student won one and lost 14 of 24 development costs
vs physical ranking, paired median +EUR 1,357, signed p90
+EUR 11,165, +0.190 ms warm stage. Uncapped physical correction
beat or matched both capped arms; student gave up median EUR 11,478
without a speed gain. Neither direct CO2 nor ENS changed.
The fixed affine/ReLU minimum exactly preserved the operating
metrics here; no speed gain demonstrated. Retain the full rule.
Next test full-plan interaction across orderings of the three
validated physical layers, not a local ranking surrogate.

### Ordering the three physical corrections
Permutations of thermal displacement, cycle cancellation and deferral
cancellation were compared on the same 24 development inputs, with
no added edits or solver. No fixed permutation had lower median
cost than the retained order. Screening every order and keeping
the lowest cost without worsening CO2 vs retained gave 15 cost
wins but only EUR 3,487 paired median and cost +153.11 ms warm
stage. ENS unchanged. Retain the single existing order; do not
train a classifier on a small development-only ordering oracle.

### Stronger matched HiGHS reference on 871622 (60 seconds)
Exactly the 24 frozen paths, independent solve budget of 60 s,
single solver thread per instance, no reference read by policy.
24 incumbents, three optimal. Signed median cost gap initially
+41.28%; combined +39.24%, EUR +10.067m net and +10.204m
excluding ENS. Only three policies fall within 5% of the
60-second incumbent; zero are certified within target against
the optimum. Median absolute regret upper bound EUR 19.793m.
Combined plan median paired ENS +84.62 MWh and direct CO2
+37,361 t versus 60-second references. The 30-second reference
median (+3.30%) substantially understates the cost gap to a
stronger comparator. The median of scenario-wise ratios is not
a ratio of aggregate cost.

### Full-pipeline warm timing on 871622
Timing starts at scenario-file read and ends at the feasible plan;
checkpoints are already loaded. Five alternated repetitions, first
discarded, and frozen objectives reproduced to EUR 0.0001. Across
24 instances, initial two-check plan median 0.286 s, combined 0.333 s.
Paired added plan time +41.16 ms, signed p90 +92.24. Independent
Pyomo construction and exhaustive constraint audit (separately
timed) took 5.52 s median for combined, max residual 4.55e-13.
Do not add medians or present audit as part of the production
decoder. Separate cold-process spot checks started.

Cold spot checks, two selected critical cases, new interpreter
per arm with existing on-disk compilation cache. Module-entry to
plan for combined 24.79 and 40.37 s; initial 24.77 and 47.86 s.
Loaded-to-first-plan combined 5.47 and 12.12 s. Time includes
imports and weights but excludes independent audit and teardown;
external process times (including both) were 41.49 and 67.27 s
for combined. These observations are not a population median
and are not head-to-head with HiGHS's solver-time budget.

### Thermal floor diagnostic against 60 s reference, 871622
Exact final-policy replay and original objective on all 24 frozen
cases. Paired component medians: fuel +EUR 8.813m, starts +EUR
30,049, missed export revenue +EUR 341,478, battery -EUR 295,097.
Thermal generation +51.89 GWh paired median. The sum of minimum
outputs implied by final-policy commitment alone exceeded the
reference thermal energy in 23/24; the positive gap between
this floor and reference generation was 44.07 GWh median. Only
5.52 GWh of thermal was above minimum at paired median. Thus at
fixed commitments even perfect redispatch cannot match the
reference thermal quantity on those cases, irrespective of costs
or routing. The reference does not hold fixed service and is
mostly time-limited, so this is not the marginal commitment value
at equal service. Next test physically screened longer contiguous
shutdowns with invariant hourly zonal ENS and exact audit.

### Tree-cut-screened thermal shutdowns
From the combined final plan, compare cost-prioritized existing
shutdown windows against a tree-message availability screen and
contiguous windows, same maximum 128 probes and same transactional
fourteen-line replacement decoder. Screen computes maximum renewable
and disposed energy deliverable to a single sink, ignoring interactions
between proposed edits; path, ramp and cost are rechecked transactionally.
On 24 development inputs, screened arm vs combined base: EUR 2.192m
and 8,112 t direct CO2 saved in paired median, 24 wins, unchanged
hourly zonal ENS, reduced minimum thermal energy 11.58 GWh median,
+11.75 ms warm correction. At matched cap versus cost-prioritized
shutdowns: median EUR -608,259, -3,058 t CO2, 21 wins and three
losses on both outcomes; +3.82 ms warm. Exact audit <=6.83e-13.
This is a physical design win in development, not yet a learned win.

### Frozen tree-cut shutdown screen on 871623
24 unseen critical networks 183--211 zones, selected from 768 with
cutoff .45508 before evaluation. Screened shutdowns vs previous
combined physical plan: EUR 2.357m and 10,153 t direct CO2
paired median savings on 24/24, unchanged ENS, minimum thermal
energy -13.986 GWh, +24.80 ms warm correction. At matched cap 128
versus the cost-prioritized window control: EUR -702,625 and
-2,587 t direct CO2 paired medians, 19 wins/4 losses/1 tie on
both outcomes; +8.59 ms stage. All audits passed, residual
<=4.55e-13. Full cumulative plan vs initial two-check policy
on same cohort: -EUR 3.771m and -10,857 t direct CO2 paired
medians, improvements on 24/24, unchanged ENS. No MILP
references loaded during design/evaluation. Proceed to matched
ranking distillation and separate post-hoc comparison.

### Learned ranking for tree-covered shutdown windows
1,536 rule-derived proposals from 24 disjoint training scenarios;
all positive when checked individually, so these labels expose
little of later competition for shared renewable sources. On 24
development cases at the same candidate set and cap 128, student
won seven and lost twelve vs physical ranking, paired median
EUR +1,419 and +19.44 t direct CO2, unchanged ENS. Signed cost
p90 +EUR 231,513, no material warm speed improvement. Programmed
minimum inputs reproduced operating metrics. Retain the physical
screen and rank; a future learnt objective should represent the
value of coordinated actions after earlier commitments are changed.

### Offline HiGHS comparisons on screened-shutdown holdout 871623
60 s references matched all 24 frozen instances; all incumbent,
none proven optimal. Signed median cost gap initial +61.77%,
pre-shutdown combined +56.51%, cost-prioritized +45.76%, tree-cover
+44.85%. Cover paired median EUR +8.10m net, +8.62m excluding ENS,
-13.17 MWh ENS and +21,506 t direct CO2 versus the incumbent.
Six within five percent of an incumbent, zero certified within
five percent of the optimum; median absolute upper regret bound
EUR 14.12m. Avoid comparing percentages across different seed
cohorts as paired effects. Next test storage-backed shutdowns
that require a supplement in a subset of otherwise deficient hours.

### Storage-backed shutdowns beyond contemporaneous surplus
After full tree-covered shutdowns, propose at most 32 further
windows where only part of the removed thermal power requires
storage. Transactionally use reachable immediate spill first,
then a storage bridge from earlier spill for exactly the
remaining withdrawal. Restore original zonal-hourly ENS and
require zero transaction residual, unchanged terminal storage,
valid ramps and audited true cost without the temporary VOLL
ledger. On 24 development inputs, bridge variant reduced cost
by EUR 858,109 and direct CO2 by 3,698 t in paired median vs
base (24/24 lower), unchanged ENS, +14.26 ms warm stage.
At matched menu and cap versus direct replacement only:
EUR -444,495/-2,209 t in paired medians, 23 cost wins and
one small loss, 23 CO2 wins no losses, +1.21 ms paired stage.
All 24 had an actual accepted storage-based shutdown. Freeze
both variants before testing independent critical networks.
### Frozen critical validation: storage-backed thermal shutdown (871624)
24/24 valid at 32 proposals, maximum original constraint residual 4.55e-13.
All 24 had an actual storage-backed stop. Versus frozen upstream plan,
paired median EUR -1,683,421, direct CO2 -6,822 t, unchanged zonal-hourly
ENS, +34.24 ms warm correction stage; 24 cost and CO2 wins, no losses.
Versus identical 32 candidates verified without bridging: EUR -993,172,
CO2 -4,218 t, same ENS, +2.41 ms median paired stage. P90 cost delta
EUR -291,190 and CO2 -1,251 t; 24/24 wins on both. No claim relative to
the optimum; the replay of 60-s references on the matching cohort is pending.
Next: separate development-only learned candidate ranking with physical
ranking at cap 32 and fixed ReLU minimum as an exact arithmetic ablation.
Training uses seeded transactional rule gains, with rejected cases scored
zero, never MILP labels. Audit and candidate verifier shared across arms.
### Distilled ranking for storage-backed stops (development, not promoted)
At most 32 proposals from the same menu and a shared verifier. The model
used 1,438 isolated rule gains from 24 separate training cases, including
253 rejected or nonbeneficial trials. On 24 development networks the
student was EUR +188,839 and +840 t direct CO2 in paired median versus
the physical ranking, unchanged zonal-hourly ENS and +26.40 ms paired
warm correction. Cost wins/losses/ties: 5/18/1; p90 +EUR 690,551.
Programming a ReLU minimum reproduced the tested student decisions;
no performance gain (+0.87 ms paired median). All plans audited; no
promotion. One-at-a-time gain does not capture sequential competition
for headroom and storage and is a plausible contributor, not established
causation. Next matched-budget control: refresh the menu after 16 of 32
checks versus a fixed menu that also skips already impossible windows.
### Offline 60-s HiGHS replay of the storage-backed cohort (871624)
24/24 paired feasible incumbents, none proven optimal. Median signed
gap relative to the same incumbents: frozen base +31.33%, direct
replacement +30.31%, storage-backed +26.82%. Storage-backed paired
median differences: EUR +7.684m net and EUR +7.155m excluding ENS,
+30.20 MWh ENS and +20,526 t direct CO2. Five within 5% of the
incumbent, zero within 5% of the optimum certified by the bounds.
Median absolute upper regret bound EUR 12.681m. No use of the replay
in the policy or its training and no cross-cohort comparisons.
### A cap on usable checks, not candidate-list positions (development)
The nominal 32-slot original ran 21 direct verifications in median.
Refilling slots invalidated by earlier accepted shutoffs gives median
32 usable checks. In 24 paired development cases, this saved EUR
350,460 and 1,283 t direct CO2, same zonal-hourly ENS, 21 wins and
no losses for cost and CO2, +2.28 ms warm correction. At the same
32 useful checks, rebuilding the list halfway adds only EUR 15,505
median savings, zero median CO2 effect (5 CO2 regressions), and
+11.63 ms. Primary frozen test: refilled static versus original.
Halfway refresh is an exploratory control, not the chosen default.
### Frozen validation of usable-check refill (871625)
24 native critical networks with 182--209 zones. Refilling the
unchanged order increased median checks from 21 to 32. Relative to
the original 32 slots, EUR -403,314 and direct CO2 -1,907 t in paired
median, same zonal-hourly ENS; 21 gains, 3 ties, no losses on cost
or CO2; +1.15 ms warm correction. Original constraints all audited
(maximum residual 4.55e-13). Re-ranking halfway gives only
EUR -8,331 median versus refill, four worse costs, five worse CO2
cases; +6.98 ms. Keep refill, not halfway re-ranking. New arm
under evaluation: preserve cap 32 usable checks, allow earlier
withdrawal from storage replenished from later otherwise-spilled
generation, with the same terminal SOC. Latency from file to plan to
be re-measured separately using the identical frozen solutions.
### Discharge before replenishment (development)
On the refilled 32-check policy, let an otherwise-uncovered shutdown
borrow from existing SOC if later unused generation can replenish it.
Extra discharge x at hour a reduces SOC by dt*x/eta_dis initially,
then decays with retention; extra charge at hour b is
x*retention^(b-a)/(eta_ch*eta_dis). Require nonnegative interim SOC,
signed line headroom and exclusive charging/discharging; both end
stocks and the original zonal-hourly ENS are fixed. Forward
replenishment comes first, reverse repair only handles unmet
withdrawals in the same trial. On 24 development cases, paired
median EUR -514,701 and -2,146 t direct CO2, 23 wins and one tie
for both, same service, +1.64 ms warm correction. All passed the
native audit. Freeze before testing fresh critical grids.
### Frozen validation of discharge before replenishment (871626)
24 critical unseen native scenarios, 180--210 zones, same 32 usable
checks in both arms. Both-direction storage versus forward-only
saved EUR 451,934 and 2,362 t direct CO2 in paired median, same ENS,
19 wins and 5 ties for both outcomes. Added warm correction time
1.82 ms in paired median; all arms passed the original audit with
maximum residual 5.68e-13. Versus the frozen upstream stage before
both storage directions and refilled search, gains were EUR 2.163m
and 11,742 t, same ENS. This is a physical-rule gain; no matched
HiGHS result for this cohort yet.
### From scenario read to native plan, warm (871625)
24 frozen cases, 5 interleaved repetitions per variant (first
discarded), models already loaded. Refilled static plan median
277.50 ms, original 277.63 ms, paired median difference +0.57 ms
and p90 +4.79 ms. Static p90 409.70 ms. These are medians of
scenario dwell times, not an accelerator-only measurement. Exact
cost/ENS/direct CO2 matched frozen per-case metrics. Separate
independent model-build + audit median 3.55 s for refill. Report
external audit and initial process separately, not as network time.
Two cold-process spot checks per arm on two of the same networks:
original 22.75/21.50 s; refill 21.46/21.21 s from module entry
through plan (fresh interpreter, cached compiled kernels on disk,
no warm in-process state). Not a population estimator or guaranteed
warm-up time. After loading, first native plan took 4.72--4.98 s
across the four processes; separate audit about 3.2--3.5 s.
### Distilled gate for reverse storage (development, not promoted)
290 sequential rule trials from 24 training cases, 138 met the
remaining withdrawal and improved actual cost. On 24 disjoint
development cases a physical impossibility filter removed median
two reverse calls with same cost, service and CO2, but took an
extra 0.26 ms warm stage. The learned gate dropped another two
calls and saved 0.63 ms versus that filter, increasing cost and
direct CO2 on two cases despite an all-positive-preserving
training threshold. ENS unchanged. Programmed ReLU min produced
the same outcomes and calls without consistent runtime improvement.
Keep the non-gated storage rule for quality and speed comparisons.
### Offline 60-s HiGHS replay of bidirectional-storage cohort (871626)
24 matched feasible incumbents, 3 optima proven. Signed median cost
gaps against those same references: base +38.46%, forward +35.17%,
both directions +31.51%. Final paired median differences versus
incumbent: EUR +8.677m net, +6.913m excluding ENS, +143.21 MWh ENS
and +10,804 t direct CO2. Two of 24 within 5% certified (relative
certificate computable for 23), three within 5% of incumbent alone.
Median absolute upper regret bound EUR 11.968m. Do not compare
absolute gap to a different cohort as a paired result.
### Fully recovered demand deferral as a shutdown fallback (development)
Same 32 usable checks and storage in both directions. Residual
withdrawals may be met through deferral in a connected zone, with
exact later recovery from otherwise unused generation. This
preserves hourly zonal ENS, terminal DR backlog, and ending SOC;
activation, tier, bidirectional ramp and line limits are enforced.
On 24 development cases, median paired EUR -131,137 and direct
CO2 -663 t, unchanged ENS; 17 cost gains, 6 ties, 1 regression
(EUR +23,006), and 18 CO2 gains, no CO2 losses. Paired warm stage
+1.17 ms; all plans audited. Freeze before independent evaluation.
### Frozen test of shutdown demand deferral (871627)
24 unseen native critical networks with 184--210 zones, same 32
usable checks. Storage + full demand recovery versus storage only:
paired median EUR -178,227 and -1,347 t direct CO2, 18 gains and
6 ties for both, exact same hourly zonal ENS and terminal storage
and deferral backlog. Paired warm correction +1.95 ms, p90 +4.11 ms.
All pass native audit (max residual 7.96e-13). Versus upstream,
combined median EUR -3.471m and -16,876 t. No within-cohort HiGHS
comparison yet. Non-learning contribution; study marginal choice
during sequential checks rather than isolated accepted windows.
### Reconciled residual cost after bidirectional storage (871626)
Reproduced exact frozen plans and decomposed their actual Pyomo
objectives against the matched 60-s incumbents without any newly
solved reference. Component-wise paired medians: missed export
revenue EUR 4.402m (20/24 higher cost), thermal fuel EUR 1.952m,
ENS penalty EUR 0.972m, thermal starts EUR 35k, excess-generation
disposal effectively zero. Signed export volume difference
-2,919 MWh median; imports 0 MWh median difference. The thermal
physical lower envelope at our commitments (ignoring nodal balance)
still exceeded incumbent thermal on 17/24, by 7,944 MWh median.
Separately, our actual thermal exceeded incumbent by 15,005 MWh
and the gap to our own envelope was 3,578 MWh median. Do not sum
component or envelope medians or infer causal attribution as
the amount attainable by an isolated change. Main next diagnostic:
whether export losses come from insufficient generation or
insufficient transfer headroom, with service and CO2 fixed.
### Distilling state-dependent rather than isolated shutdown gains
Development. Generate 2,789 counterfactual trials (2,213 with
positive gain) over real sequential prefixes in 24 separate
training cases. Starting after eight unchanged checks, the model
can rerank the next four viable windows, with 32 actual trials
in total and the same exact verifier. On 24 development inputs:
EUR -56,535 median, 19 wins/2 losses/3 ties, same ENS,
zero median direct CO2 gain (11 reductions and five increases),
+2.73 ms paired warm. ReLU minimum matches all measured outputs.
Freeze weights and thresholds; on the new cohort compare also to
a non-learned adaptive rule with the same four-option access.
### Frozen generalization of sequential distillation (871628)
24 independent 180--212-zone critical networks, 32 actual trial
checks per arm. Unchanged checkpoint and decision margin. Versus
the best previous static physical ranking with DR: EUR -41,777
paired median, 15 wins/2 losses/7 ties; direct CO2 -97.2 t median,
12 wins/2 losses/10 ties; all zonal hourly ENS identical; warm
stage +2.40 ms median (+4.66 ms p90). Against a nonlearning
adaptive ranker with the same four-option access: EUR -39,501
median, 14 wins/2 losses/8 ties; direct CO2 median zero, 11 wins
and 3 losses; +0.23 ms median. Programmed ReLU min reproduced
economic/service outcomes, no reliable speed advantage. This
supports a small cost benefit from learning, not an unconditional
dominance, an emissions benefit versus adaptive, or a MILP claim.
### Same-hour physical export potential (development)
From the frozen storage+DR plan, use only currently spilled
renewable/overgen energy, and optionally turbine-headroom mass
that was otherwise spilled from a reservoir. The cut test gives
the exact reachable amount at the market node on the existing
signed residual tree, then market headroom caps it. Both choices
match the same-hour energy bound; raw unused supply median
179.44 GWh (183.94 GWh including turbine-ready spill), but
market-node deliverability median zero even before its cap.
Only one case gains (about 2 MWh/EUR 1,919), and simultaneous
hydro delivers zero extra in all. Same CO2, same ENS. This is
congestion at the relevant hours rather than a larger price
or broader route enumeration problem. Test whether water can
be released earlier and restored by avoiding later spillage.
### Re-time reservoir release for export (development, not retained)
Tested earlier export of reservoir output, offset by exactly
reducing later spills while keeping ending reservoirs, imports,
thermal energy and zonal-hourly ENS unchanged. This recovered
zero additional MWh on all 24 development plans beyond the
same-hour correction. At this stage neither directly routing
discarded energy nor this specific water re-timing closes
the export gap. The next controlled arm uses ramp-feasible
unused nuclear capacity with positive export margin, so it
can alter supply near the constrained market interface.
### Offline 60-s HiGHS replay of shutdown demand-response cohort (871627)
24 matched feasible incumbents, 5 optima proven. Signed median
cost gaps on this same cohort: +55.89% base, +38.64% storage
alone, +36.09% storage and fully recovered demand response.
Final paired differences versus incumbent: EUR +8.048m net,
+6.722m excluding ENS, +179.69 MWh ENS and +14,903 t direct CO2.
One case within 5% certified, two within 5% of incumbent; median
absolute upper regret EUR 9.775m. Reference excluded from policy.
### Nuclear headroom export test (development, not retained)
After the best storage/DR physical plan and same-hour spill
export, the further ramp-feasible positive-margin nuclear
headroom was 178.1 GWh median before lines, but zero reachable
at the market in paired median. No additional export even in
individual cases (0/24), no change in cost, direct CO2 or ENS.
The issue persists for another supply resource: fixed hourly
flows, not just how much unused generation exists. Test a
demand shift specifically valued at its export margin, with
exact full recovery and unchanged unserved energy.
### Re-time demand to make room for exports (development)
Deferring eligible load routes freed power toward a temporary
market withdrawal. Recovery is fully supplied by otherwise unused
electricity later. Debit/credit actual export and DR prices, restore
original zonal-hourly ENS; imports, fossil generation, and ending
states unchanged. On the frozen 24 development plans, route8
improved 11, tied 13 and worsened none; median cost/export gain
over all 24 was zero. In the 11 improving cases, median EUR
191,408, 168.5 MWh added export; max EUR 657,168. Route4
improved 10; route8 beat it on ten at a further 1.69 ms.
Route8 vs base +6.08 ms stage, no median change ENS/CO2.
All audited, maximum residual 1.98e-10. Do not retain as default
on this evidence; targeted opportunity screen is optional.
### Candidate breadth versus usable-check budget (development)
Keep the storage+fully-recovered-demand verifier. Widening the
admitted withdrawal not covered immediately from 35% to 70%
adds 139.5 candidate windows median but makes cost EUR 70,021
worse at 32 actual checks, 7 wins and 14 losses. At 64 checks,
widening still costs EUR 58,801 more in paired median. In
contrast, with the original 35% menu, increasing 32 to 64
checks saves EUR 899,640 and 4,324 t direct CO2, 22 gains and
2 ties, same ENS, +7.72 ms warm correction. Freeze and validate
the larger budget; do not infer a better model from more search.
### Frozen budget/breadth tradeoff (871629)
24 independent 181--209-zone critical cases, full storage+DR
verifier. Original menu with 64 vs 32 usual checks reduced
cost paired median EUR 530,947 and direct CO2 3,648 t; 19
gains, 5 ties for both; zonal-hourly ENS unchanged, +7.58 ms
warm correction. Wider menu increases median cost EUR 45,242
at 32 and EUR 25,098 at 64; retain the narrower selection.
This is search effort, not learning. Next test an exact faster
implementation of the same menu so more checks fit the latency.
### Compiling the unchanged arithmetic menu (development)
The compiled candidate enumerator preserves range construction,
ramp screening, exact tree coverage, scores and deterministic
ordering. At cap64, 24/24 development candidate lists and all
output matrices bit identical to the Python reference. All
24 faster, paired warm correction median -7.30 ms (p90
-2.79 ms); no cost/service/CO2 change. Test 64 with compilation
versus the former 32 end to end on the independent frozen cohort;
do not infer the combined latency from independent medians.
### Combined quality/latency check (871629)
Scenario-file read through final plan, weights already loaded:
32 original checks median 288.25 ms; 64 compiled checks
median 284.35 ms. In paired differences +0.79 ms median, p90
+6.37 ms, 64 absolute p90 357.66 ms. Five alternating repeats,
first omitted, independent model-build/audit measured separately
(3.45 s median for 64). All 24 exact metrics match frozen
solutions, so the 531 kEUR/3,648 t improvement observed there
does not entail a material measured warm median slowdown.
Not a cold timing or proof of strict latency equality.
### Offline 60-s HiGHS replay of 64-check cohort (871629)
24 feasible incumbents, five proven optimal. Original menu gap
+50.19% at 32 actual checks and +48.96% at 64; broad menu
+50.19% and +49.38%. For the 64 narrow arm paired median
EUR +10.104m net and +7.198m excluding ENS, +470.97 MWh ENS
and +6,111 t direct CO2 vs those same incumbents. One within
5% certified (23 computable), three within 5% of incumbent.
These unchanged references show a small gap reduction, not
attainment of the target or comparability across different lots.
### Dual cost-carbon ranker at 64 checks (development)
5,146 counterfactual prefix trials, 3,614 positive cost gains,
24 training networks separated from 24 development ones.
Two heads learn verified cost and avoided direct CO2; score
uses 100 EUR/t as an experimental weight, not a market input.
Against the matched adaptive physical control, cost gain was
only EUR 2,818 paired median (12 wins, 9 losses, 3 ties);
direct CO2 and ENS medians unchanged (9 CO2 losses).
No material stage timing difference (-0.13 ms paired), and
fixed arithmetic weights reproduced output metrics.
No promotion or retuning on validation cases. Next target
service directly, not just cost at constant service.
### Reducing realized ENS after the 64-check plan (development)
Use storage in both directions and fully recovered demand deferral
against actual zonal-hourly unserved energy, not the synthetic
shortfall used inside shutdown checks. Retain all original thermal
generation, market quantities, terminal storage and terminal DR.
On 24 development plans combined route8 saved 229.97 MWh ENS
and EUR 2.080m including the modeled ENS penalty in paired
median; cost before penalties increased EUR 47,919. Direct CO2
unchanged. 20 wins/4 ties in both net cost and service, all
audited, +5.64 ms warm stage. DR-only route8 saves 185.82 MWh;
the combined arm saves a further 32.88 MWh in paired median.
One combined net-cost loss relative to DR-only with identical
service on that case; flag marginal coupling tradeoff. Freeze
independent validation. Do not equate modeled ENS penalties
avoided with a cash saving.
### Frozen real-service validation (871630)
24 unseen critical networks, 183--210 zones. After fixed 64
shutdown checks, bidirectional storage plus DR on depth8
cut paired median ENS by 393.76 MWh and net cost by EUR
3.220m, with unchanged direct CO2 and imports/exports.
Cost excluding modeled shortage penalty rose EUR 78,903
paired median. Both ENS and net cost improved on 21 plans
and tied on three. Full audit max residual 4.83e-13, warm
correction +5.92 ms. Median total ENS per arm 763.60 MWh
baseline / 383.07 DR-only / 257.48 combined (not differences
of paired medians). Combo vs depth8 DR-only avoided another
88.63 MWh median; ENS worse on three despite the better
median, so report both and evaluate alternative priority.
Reference 60-s HiGHS replay separate and pending.
### Offline 60-s HiGHS replay of real-service cohort (871630)
24 matched feasible incumbents, two proven optimal. Signed median
cost gaps on this same cohort: +27.53% base, +25.42% DR4,
+20.45% DR8, +17.79% with combined service recovery. Combined
paired differences versus incumbent: EUR +4.808m net, +4.797m
excluding ENS, 0 MWh median ENS difference, +4,066 t direct CO2.
One case within 5% certified (23 relative certificates computable),
same one within 5% of incumbent; median absolute upper regret
EUR 6.104m. Service parity in median is not per-case equivalence.
The comparison is strictly offline and conditioned on the same
24 cases; the result does not generalize to other scenario sets.
### Distilling the order of service recovery (development, not promoted)
560 non-tied rule pairs on selected subsets of actual deficits
from 24 distinct training networks. No solver labels; fixed
storage-first/DR-first, simple physical adaptation, learned
adaptation and exact programmed min compared, one suite each.
On 24 development nets learned order gives zero median change
in cost, service or CO2; improves ENS 5 cases but worsens 2,
and loses 6 net-cost comparisons (wins 4). Cost excluding
ENS is higher on 10 and lower on none. Fixed programmed min
reproduces all outputs and no consistent timing gain. Retain
storage-first. Next test diverting existing exports to unmet
loads when VOLL exceeds export price, without extra fossil use.
### Reassign existing exports to unmet load (development, not retained)
No added fossil or imports. Route from the market along the
signed residual tree to local deficits, withdrawing exports
only when the shortage penalty is higher than the export tariff.
On all 24 development plans after combined service recovery,
the exact root-source tree correction moved 0 MWh and changed
none of the scores. The programmed ReLU and standard minimum
match to tolerance. The benchmark can still have shortages
and simultaneous exports across a congested tree; this is
not evidence that canceling exports alone would serve them.

### Same-hour tree service from already available power (development)
The signed two-pass tree matches existing unserved load to disposed
generation and currently unused wind or solar, holding market, thermal
commitment/dispatch, storage and demand shifting fixed. On 24 development
networks the correction moved 0 MWh and changed neither cost nor direct
CO2, despite searching the entire signed tree, not restricted routes.
The fixed ReLU clip reproduces the standard minimum at audit tolerance
(4.55e-13 maximum audit residual). The clip version adds 0.123 ms warm
stage time; programmed clipping adds another 0.014 ms in median.
This rules out this particular same-hour change with the rest of the
plan frozen, not alternative plans that move generation in time or space.
Next test: ramp-safe nuclear headroom and the same residual network.

### Ramp-safe nuclear headroom for service (development, not retained)
On the same 24 development plans, route increases in nuclear
output bounded by nameplate and neighboring nuclear ramps over
the full signed tree to actual residual ENS. Keep all other
production, market and terminal states fixed. This dispatch
moved 0 MWh on each case and changed neither cost nor direct CO2.
Maximum signed energy audit residual 4.55e-13. Added stage
latency 0.106 ms warm. Programmed ReLU min reproduced the same
plan and added another 0.006 ms in median. This does not test
whether such a source can support earlier cheaper commitments.
The next two tests are the matched offline cost decomposition
of 871630 and nuclear as backup inside a proposed thermal stop.

### Exact component replay after actual-service recovery (871630)
All 24 combo8 costs reconstruct with the populated Pyomo objective and
match their saved audited values before the reference is opened. Compared
with the same HiGHS-60-s incumbent, paired median premiums are EUR 2.594m
in missed export credits (22/24, 1,587 MWh less exported), EUR 797k in
thermal fuel (21/24), EUR 338k in DR and EUR 47k in starts. Modeled shortage
penalties and extra disposed generation have zero median difference.
Net cost excluding ENS remains EUR 4.797m above reference. Thermal energy
is 5,648 MWh higher, with 2,605 MWh dispatch slack above our commitment ramp
floor in median; the floor itself is 1,478 MWh above the incumbent on paired
median and above on 15/24, even ignoring nodal balances. These medians are
not additive nor causal reallocations. Nuclear output differs by only
0.014 MWh in median. Keep serving deficits while seeking useful joint
thermal/export moves; do not reward emission increases with export credits.

### Ramped nuclear as final backup within proposed thermal stops (development)
Same 24 development networks, same ordered menu and cap of 64 actual
checks. After renewable cover, bidirectional storage and recovered
demand shifting, allow incremental ramp-feasible nuclear delivery over
the full signed tree to cover the balance of a proposed stop. Compare
after applying the same actual-service recovery. None of the 24 plans
used this backup; cost, ENS and direct CO2 were unchanged in every case.
All audits passed; max energy residual 4.55e-13. Added warm latency
1.54 ms for this stage; the programmed clipping version reproduced the
outputs and provided no speed benefit. Do not retain or distill.
This does not test a different proposal menu or replacing ramped output
with joint movements elsewhere in the plan.

### Conditional redispatch with protected service and direct emissions (offline)
Four exploratory 871630 cases at ranks 1, 8, 16, 24 by ex-ENS cost gap.
Fix ENS at every zone-hour, cap direct CO2 and aggregate imports at their
own hybrid values, and use 20 seconds of HiGHS per arm. With all binary
modes fixed, all four conditional LPs solved to optimality; median gain
EUR 1.955m (range 0.509m--2.433m), direct CO2 down 1,276 t paired median.
Allowing only thermal commitments and start indicators to change gives
four viable incumbents (one optimal) and median EUR 4.354m versus hybrid,
another EUR 2.241m median paired relative to the fixed-mode solution.
Median direct CO2 fell 3,130 t relative to the hybrid. When all modes
are released no incumbent was returned in 20 s; not evidence of no gain.
With fixed modes, battery costs and paid demand response fall roughly
EUR 347k and EUR 341k median, respectively. Fixed terms were reconciled
out of the Pyomo objective constant in the component readout. Quantities
and commitment both matter on these selected cases. Diagnostic only:
aggregate results, no schedules or labels used by the policy.
Next: solver-free bidirectional storage retiming for exports.

### Reverse storage bridge to earlier exports (development)
After actual-service correction, compare no change, a forward bridge
from unused renewables to later exports, and an additional reverse
bridge: advance exports from available storage, then restore exact
ending SOC from otherwise unused output. Depth 8, unchanged hourly
nodal ENS, commitments, thermal generation and imports. The reverse
bridge improves net costs on 10/24 development cases at 0 losses
versus the forward-only comparator; unconditional median zero,
conditional medians EUR 211,486 saving and 124.63 MWh more exports.
Forward-only gains on six cases versus no change. Both passes add
2.17 ms versus no correction, of which reverse adds 0.819 ms paired
versus forward. Audit max residual 4.55e-13. Fixed ReLU clipping
reproduces outcomes and no material change in time. Compare an
8-target distilled student to an equally capped physical ranking
and the unrestricted teacher. Train only from teacher actions on
a separate 871631 cohort; reserve another cohort for frozen testing.

### Distillation of reverse export targets (development)
A separate 24-tree training cohort (871631) gave 39 physically eligible
target-hours, 17 with a positive action from the unrestricted rule
(100 percent of its realized training gains covered by our features).
The student predicts realized cost gain, then uses the same feasibility
decoder as a matched physical ranking. Both select the top eight inputs.
On 24 development trees, student versus physical: 2 cost wins, 3 losses,
19 ties and zero median gain with ENS and direct CO2 identical. Versus
the unrestricted teacher it lost four, won none, and was 1.09 ms slower
in median at the stage including feature calculation. Exact programmed
min matched the student's outputs, without a speed advantage. No
promotion; freeze the physical rule and both rankings for an independent
replay (871632), with the unrestricted reverse/forward comparison
primary and the capped selectors exploratory.

### Frozen validation of earlier exports from storage (871632)
Native 24 unseen critical networks, 182--211 zones. The unrestricted
reverse bridge reduced net cost on nine and regressed on none versus
forward-only. Overall paired median zero; conditional median EUR 91,675
and 78.83 MWh more exports, total EUR 3.06m saved over the whole cohort.
No change to node-hour ENS, direct CO2, commitments or gross imports.
Added warm stage latency median 0.885 ms. Maximum audit residual 5.12e-13.
At a matched eight-target cap, frozen student gained once, lost twice and
tied 21; largest increase was EUR 511,421 and there was no median gain.
The teacher outperformed both capped selectors on two cases and ran
1.12 ms faster than the student in median including feature calculation.
Exact programmed min reproduced its metrics without a meaningful speed
improvement. Keep the physical correction optional; do not promote
learned ranking. Next: move a scheduled late discharge earlier and cover
its late energy from unused generation, at fixed ending inventories.

### Transferring an already planned late storage discharge (development)
After both storage-export directions, advance a planned discharge to an
earlier export hour, replacing the lost later output with unused
generation. The extra earlier discharge x and the late decrease
rho^(b-a)*x preserve terminal inventories. Across the 24 development
cases no schedule changed; audit residual at most 4.55e-13, median
incremental warm time 0.094 ms, and programmed clip had the same results.
This late-discharge substitute is not retained. Next test from the
same control: cancel storage cycles to export the forgone charge,
cancel opposed co-located storage cycles, advance scheduled reservoir
release, and cancel expensive DR with forgone recovery routed to market.

### Four additional market-directed cancellation contracts (development)
From the forward-plus-reverse export plan, test independently and then
stack four rule additions: cancel a storage cycle and sell foregone
charge; cancel opposed co-located battery and pumped-storage cycles;
advance scheduled reservoir output and replace the later energy; undo
deferral with a paired reduction of recovery and sell the freed energy.
On the 24 development trees none of these extensions changed a plan,
even in the stacked arm; no cost, ENS, emissions or volume gain.
The stack adds 0.317 ms warm; programmed min is identical, not faster.
Four separate positive controls confirm that the kernels move energy
when constructed headroom exists. Preserve the negative result and
do not promote any. Next: cross-zone counterflow on combined signed
paths rather than requiring both storage assets at one node.

### Counterflow across two different storage nodes (development)
Extend the opposed-cycle cancellation to two separate nodes via bounded
signed paths, summing both contributions on shared late lines before
applying limits. Positive control deliberately saturates that shared
line and passes in both ordinary and programmed form. On 24 native
development cases there were no additional actions or score changes,
even allowing battery/battery, pumped/pumped and mixed pairs.
Added warm stage time 0.459 ms; never worsened direct emissions or
service. This far-market heuristic is not retained. Pivot to action
priors: alter thermal and flexibility outputs of the learned network
before running the common downstream correction rather than adding
another market-directed final edit.

### Portfolio of upstream thermal output perturbations (development)
Run the downstream arithmetic policy after alternate initial intents,
and accept only plans no worse than the regular hybrid in hourly zonal
ENS, direct CO2, aggregate imports, and cost. On 24 development trees
the guarded portfolio saved on eight, with no regressions by design;
overall median zero, median conditional EUR 114,315, largest gain
EUR 1.184m. Two cases improve ENS and seven improve direct CO2.
Extra computation across all variants is 0.451 seconds paired median.
The four selected responses to a lower thermal prior are genuine edits.
The other four had been labeled as flexibility scaling; a replay of
the input signals found the battery, pumping and DR intent channels zero,
so multiplying them by 0.65 is a no-op. Their gains are from replaying
the unedited fallback through the later chain, not from changing
flexibility. The joint arm and thermal-only arm are identical.
Do not promote this expensive portfolio. Next: substitute one
thermal proposal for the second original local proposal, with the
same exact replay budget, common final guards and a ReLU comparison.

### Upstream thermal proposal at equal final replay count (development)
Keep a common downstream-evaluated unedited fallback and the same
local candidate screen. Where two local replays are admissible, replace
the second by the lower-thermal network-output proposal; keep the first
local proposal. Both allocating policies take the best strictly guarded
full plan against the common fallback, not against one another.
Equal actual replay counts; 21/24 cases had a swappable slot.
The mixed allocations win 3, lose 10 and tie 11 cost comparisons,
with no median gain. Service improves once and worsens once; direct
CO2 improves three times and worsens eight. Paired warm E2E median
is 4.4 ms faster, p90 15.6 ms slower, so no robust speed claim.
Programmed and standard clipping give the same physical plans.
Do not promote. Next try changing the initial anchor *before* the
learned search, so each fixed-budget run searches around its own
starting plan. Compare fossil and explicitly nonzero storage intents.

### Changing the starting plan before the frozen learned ranker (development)
One pipeline run per arm, same allocated repair/search budget: replace
the physical anchor before learned ranking by a lower-thermal plan or
by a plan with explicitly nonzero anticipatory storage intentions.
The latter is exercised on a positive control; it is not the previous
no-op scaling. On 24 native cases neither default is acceptable:
thermal anchor +EUR 52,115 median, 9 cost wins/15 losses, total ENS
worse on six; storage anchor +EUR 77,162 median, 8 wins/16 losses,
total ENS worse on five, +259 t direct CO2 median. Departure from
original hourly zonal service is documented, not hidden by medians.
Same allocated budgets do not force the same number of admissible
local proposals. Programmed clipping reproduces each plan with no
consistent latency result. Do not retain either ungated choice.
Next compare exact caching of static routes to reduce computation and
a cheap physical anchor gate that can keep the unmodified starting plan.

### Exact per-scenario reuse of static tree paths (development)
The full standard learned-plus-physical policy includes eight repeated
calls in median to enumerate paths of the same depth in an unchanged
scenario topology. In an isolated harness, memoize these arrays only
within one inference. Alternate original and reused paths over seven
runs; discard first run per arm; include scenario read and plan build,
not independent audit or process startup. All 24 development plans
were bit-identical in all arrays and both scalar objectives. Audit max
4.55e-13. Median warm times 308.49 ms original and 260.11 ms cached,
paired median saving 44.44 ms, paired p90 delta -37.73 ms; all 24 faster.
This is engineering of the same policy, not a learned quality gain.
Need freeze and replay on a fresh topology cohort, plus note memory
and cold process overhead separately.

### Strict early gate for changing the starting plan (development)
One learned pipeline at the selected anchor. Admit only early physical
plans with no worse cost, hourly nodal ENS, fossil output or imports.
On 24 native grids the gate chose the default on three, fossil on ten
and explicit storage on eleven. After the learned and final stages it
cost EUR 50,649 more in paired median, won six/lost fifteen/tied three,
worsened total ENS three times and direct CO2 twelve times, +106 t in
paired median. Warm additional median time 13.72 ms. ReLU exact when
compared with arithmetic thresholds. Protecting the initial plan did
not protect the final plan; do not retain this gate. Prefer enforcing
non-regression on final audited candidate plans. Next, try paying for
additional exact shutdown validations from time saved on path building.

### Frozen topology-reuse validation (871633)
Pre-registered cache and evaluator, 24 new critical trees, 181--211
zones. All 24 computed exactly the same validated plan and scores.
Warm end-to-end from scenario read to final plan medians 313.85 ms
original and 267.56 ms cached; paired median saving 45.46 ms,
paired p90 time difference -36.84 ms, all 24 faster. Same hash and
repair budgets, median eight repeated path builds skipped, maximum
audit residual 5.68e-13. Independent audit and startup are separate.
This validates the systems acceleration, not a smaller MILP gap.
Next spend freed time on exact 96/128-check alternatives while
retaining the 64-check plan as a final non-regression comparator.

### Fresh-process probe for topology reuse (two 871633 cases)
Two fixed-index cases (196 and 194 zones), exact SHA-256 plan match,
alternated arm order, existing persistent disk compilation caches.
Whole fresh Python process times were 35.66/37.64 and 32.46/36.10 s
(original/cached). The once-initialized first plan was 4.97/5.03 and
4.89/4.67 s. Do not infer a cold acceleration from the warm result
or infer a stable cold cost from this two-case probe. Peak resident
working set in the cached arm was +6.84 MiB and +8.72 MiB; absolute
working set 1.38--1.39 GiB including libraries and model loading.
Reported plan latency for the reusable inference service remains
the paired warm benchmark, not process startup.

### Reinvesting path-cache savings in more exact candidate checks (development)
Reuse the same underlying shutdown search at checkpoints 64, 96 and
128 actual candidate checks (or exhausted menu), replay the same final
service and market correction for distinct snapshots, and retain an
extension only when it does not increase cost, nodal hourly ENS,
direct CO2, or aggregate imports against the exact 64-check plan.
24 audited development cases: 17 cost and carbon wins and seven ties;
paired median -EUR 228,036 and -953 t direct CO2, unchanged ENS.
Selected caps 64/96/128 on 7/6/11 (cap is an upper bound, not a count).
From scenario read to final plan, warm medians 292.75/246.08/259.61 ms
for uncached 64, cached 64 and extended cached respectively.
Extended versus uncached 64 paired median -32.36 ms, p90 -13.62
ms, all 24 faster; versus cached 64 +17.24 ms. Independent audit
residual at most 4.55e-13. No labels and no mathematical solver in
generation or policy check. Freeze unchanged on new 871634; archived
871630 references used only for evaluation, not validation training.

### Frozen joint cost, carbon and speed validation after reinvestment (871634)
24 new native critical networks, 183--210 zones. No changes after the
freeze. Extended cached 64/96/128-check selection improves both net
cost and direct CO2 on 13 cases and ties 11; paired medians -EUR 48,512
and -253 t direct CO2, unchanged hourly nodal ENS and imports.
Cost excluding modeled shortage penalties falls by the same amount.
Chosen caps 64/96/128 on 11/7/6. All 24 faster against old uncached64,
paired E2E warm median -30.93 ms, p90 -8.08 ms. Against the fastest
cache-only 64 implementation, spending the additional compute costs
17.84 ms in paired median. Thus the extended variant dominates the
old policy on the measured four axes but trades latency for quality
against cache-only. Maximum audit residual 4.55e-13. Neither method
uses an optimization solver or targets at plan time. The previously
archived HiGHS comparisons will be replayed separately on 871630.

### Separate archived comparison of the extended search with HiGHS (871630)
Build plans before opening the matching archived 60-s references.
All 24 have feasible incumbents, two proven optimal. On this same
cohort the signed median cost gap is +17.786% at 64 checks and
+17.674% with extension; paired median ENS difference to the
incumbents remains zero. Direct CO2 difference falls from +4,066
to +3,327 t; cost excluding shortage penalties gap falls from
EUR +4.797m to +4.316m. Upper bound on absolute regret has median
EUR 5.132m after extension (versus 6.104m). Still one within 5
percent certified, 23 computable relative certificates. These are
paired benchmark comparisons with time-limited feasible solutions,
separate from the 871634 validation. The 5 percent target is not met.

### Distillation of a single final continuation replay (development)
24 distinct training networks (871631), 48 labels from arithmetic 96
and 128 continuations, 30 positive under the common final safety
guard. Never use MILP. Student vs physical raw cost ordering at
one eligible continuation replay each on 24 development examples:
zero wins, seven cost and CO2 losses, 17 ties, no ENS differences.
Cost p90 disadvantage EUR 608k; median zero, not a win. Against the
unrestricted physical verifier student lost ten while saving one
replay in median and only 1.75 ms paired median warm (+10.95 ms
at p90). Programmed clipping of the learner feature preserves all
plans without a material timing improvement. Continue verifying
both distinct extensions; the learned selector is not retained.

### Additional final service pass using cached depth-14 paths (development)
From the exact guarded extended plan, compare no change with one
more identical depth-8 service pass and one depth-14 service pass.
Depth 8 changes none of the 24. Depth 14 restores 115.50 MWh total
across four cases (conditional median 27.92 MWh), no worsening or
additional direct CO2/imports. Cost paired median zero over all cases;
among the four it falls by EUR 245k including shortage penalty but
rises EUR 7.94k excluding it. Track this explicitly as service value,
not cash savings. Depth-14 pass adds 0.709 ms warm median with the
path maps already available; max audit residual 4.55e-13. Freeze on
871635 for replication, neither accept deployment nor train on the
development comparison alone.

### Frozen additional service pass (871635)
24 independently generated high-criticality grids, 182--211 zones.
Extra8 changes none, while Extra14 restores 703.22 MWh across ten
cases without worsening any node-hour, with unchanged direct CO2
and imports/exports. Conditional median improvement 47.15 MWh on
the ten, overall median zero. Net cost including modeled shortage
penalties falls by EUR 488k conditional median; actual cost excluding
modeled penalties rises EUR 10.50k conditional median, EUR 189.4k
total. Extra14 warm added stage median 0.955 ms, p90 6.69 ms.
Audit max 4.55e-13. Good optional reliability feature, not a pure cash
or median improvement. Next paired read-out on the same archived
HiGHS cohort, separate from this frozen topology test.

### Wider shutdown-window menu (development 871623)
benchmark_native_expand_shutdown.py, 24 grids. Preserve the first 64
actual verifications and the same final service guard exactly; beyond 64
include all contiguous durations 1--12 h plus the full run, at the same
96/128 caps. Identical 64-check plans in all cases. Although the wider menu
yielded an accepted new-duration proposal on 19 cases, replacing the old
extension made final cost worse on 12 and better on six (six ties):
paired median +EUR 14.45k, p90 +EUR 586.68k. Direct CO2 had zero median,
11 losses/seven wins and p90 +2351 t. No change in ENS; warm end-to-end
median +7.82 ms; max audit 4.55e-13. Extra candidates displace useful old
candidates at fixed budget. Reject this broad menu; no training or blind
validation on its back. Any further expansion should preserve the full
old incumbent, not merely the common 64-check fallback.

### Extra service pass against the same archived 60-s HiGHS references (871630)
benchmark_native_reinvest_service_refs.py checks the exact baseline replay
against cache_reinvest_refs before the protected depth-14 pass. Audit is
independent. There are 24 feasible archived HiGHS incumbents, only two
proven optimal. The extra pass restores 442.19 MWh across six cases,
without changing direct emissions, and lowers the median absolute gap
to the incumbent from EUR 4.755m to EUR 4.654m. The median relative gap
is unchanged (17.674%), as are paired median ENS (0 MWh) and direct CO2
(+3327 t). Excluding shortage penalties, the median cost gap remains
about EUR 4.32m; only one instance meets the certified 5% threshold
among 23 with computable relative bounds. No new solve and no new timing.
The next development test preserves the full 128-check incumbent and
runs the original menu to 160/192 checks, measuring added warm latency.

### Continue the exact menu beyond 128 checks (development 871623)
benchmark_native_continue_shutdown.py freezes the original menu and
compares 64/96/128 to 64/96/128/160/192. The exact comparator schedule
is bit-identical in the extended run and remains the final fallback;
new checkpoints must beat it without worse hourly zonal ENS, aggregate
imports, or thermal production (proportional to direct CO2 here).
All 24 plans passed the independent audit (max residual 4.55e-13).
Eight improve in both cost (with or without shortage penalty) and
direct CO2, 16 tie, none loses quality. Conditional paired medians on
the eight are savings of EUR 297.19k and 1477.44 t direct CO2; overall
medians zero. ENS, gross imports and exports did not change.
Full warm latency +11.43 ms paired median, +26.21 ms p90. Original
menu continuation is a quality/time trade-off, not a learned gain.
Frozen ungated replication fixed before opening seed 871636
(pool 640, same pre-existing generator, hashed module and checkpoint
in protocol.json). Report separately and do not adjust after seeing it.

### Frozen continuation result (871636)
24 new native critical trees, 181--207 zones. Five of 24 plans improve
vs the exact 128-check control, all five also lower direct CO2; 19
unchanged. Conditional median improvements EUR 175.27k and 972 t, total
EUR 1.495m and 7426 t. Overall paired medians zero. ENS and gross
imports/exports unchanged. Extra end-to-end warm time +2.03 ms paired
median, +27.70 ms p90. Audit residual max 4.83e-13. This corroborates
the budget trade-off but does not estimate a new HiGHS gap. All five
gains happened only when the old 128 checkpoint itself already beat
the 64/96 checkpoints, as in development. This suggests a continuation
gate. Freeze that gate before any third-cohort test, with no tuning on
871636. An exact resumable iterator is needed to avoid redoing work.

### Adaptive continuation development (871623)
benchmark_native_adaptive_shutdown.py uses a resumable exact stream.
Stop at the best 64/96/128 incumbent unless the 128 snapshot itself won;
then continue to 160/192 under the existing protections. Test arm and
unconditional arm return identical outputs on all 24 development trees
including the eight wins vs capped128. Eleven cases continue. The
paired latency difference vs unconditional is only -0.29 ms median
and +3.50 ms p90, so no robust speedup is established: many menus are
already exhausted without the rule. Vs cap128, adaptive +3.50 ms paired
median and +26.82 ms p90. Original unconditional outputs are also
matched exactly; audit max 4.55e-13. Freeze the exact gate and timing
before opening 871637. In parallel by design but not by timing, prepare
solver-free labels on a separate training lot for predicting whether
one can return the 96-check incumbent without losing final quality.
Do not infer a trained-model benefit from the arithmetic gate.

### Adaptive continuation on unseen trees (871637)
24 new high-criticality grids, 181--209 zones. The adaptive rule only
continues on seven, yet produces exactly the same 24 plans as the full
192-check policy; six lower both cost and direct CO2 vs capped128, 18
tie. Conditional median improvement EUR 173.74k and 1477.80 t;
unconditional medians zero, ENS and gross imports unchanged. One case
has 21.18 MWh fewer gross exports. Warm adaptive minus unconditional
full-chain + audit-excluded latency: paired -1.28 ms median, +2.87 ms
p90, 16 faster and eight slower. Compared with cap128, +0.82 ms
median and +23.71 ms p90. Audit max 5.40e-13. This validates the rule's
quality on this cohort, not a substantial speedup. Cohort execution
resumed after case 10; within each case arms remain alternated and
timed together, with warm repeats after the initial invocation.

### Fixed-fossil merit swap at two and fourteen hops (development 871623)
benchmark_native_thermal_merit_swap.py uses signed residual path capacity
and exact neighbor-hour thermal ramp bounds on the final 128-check plus
extended-service plan. It keeps every other component fixed and keeps
each hour's total fossil generation fixed. Neither path depth changes
any plan on the 24 development trees. This is structural: scenario_loader
sets the same thermal fuel, variable cost and carbon factor for every
zone within an instance. A fossil-fossil transfer at equal total
output cannot reduce this cost or direct CO2. The added cached-path
stage costs 0.30/0.58 ms warm median at depth 2/14, and all plans pass
audit at 4.55e-13. Reject for the current model, rather than trying to
learn a zero signal; thermal-to-nonfossil substitutions or commitment
changes are needed to reduce this cost.

### Distilling the decision to stop at 96 checks (training 871631, development 871623)
collect_native_shutdown_gate.py replays two audited, solver-free variants
on each scenario. Features are restricted to information available at
96 exact checks; the target is whether continuing the accepted physical
rule improves cost, ENS or direct emissions. Eleven of 24 training and
11 of 24 development instances benefit from continuing. The small
regularized logistic head at fixed 0.10/0.20/0.35 probability cutoffs
stops on 6/6/7 development cases with no quality loss. At those same
counts, a retrospective matched-coverage arithmetic ranking does the
same. Always stopping misses 11, with EUR 9.037m higher total cost and
39,553 t greater direct CO2 across the development lot (same ENS).
Differences are based on replay of audited schedules, not a latency
measurement. No demonstrated advantage of a learned intervention
over the simple control; do not promote or freeze a new policy for it.

### Nuclear replaces fossil at fixed service (development 871623)
benchmark_native_nuclear_thermal_swap.py starts after the extended
service correction, holds all commitments and non-generation decisions
fixed, and uses exact ramp and signed residual path limits. Two hops
change none of 24 plans; fourteen hops reduce cost and direct CO2 in
18/24, with paired medians -EUR 7.59k and -30.97 t. ENS, imports and
exports unchanged; audit max 4.55e-13. Additional stage warm median
1.20 ms (pre-built depth-14 paths), versus 0.41 ms for two hops
(excluding its route setup). Not a new end-to-end time measurement or
evidence of a lower HiGHS gap. Next test removes the hop cutoff with
a two-pass tree and checks fixed ReLU weights against arithmetic
clipping and the depth-14 rule on the same initial plans.

### All-depth nuclear-to-fossil tree exchange (development 871623)
benchmark_native_nuclear_thermal_tree.py replaces path enumeration by
bottom-up residual supply/demand messages and top-down balanced edits.
At fixed hourly service, commitment and market transactions, the tree
rule improves on the baseline on 18/24, with paired medians -EUR 7.60k
and -30.98 t direct CO2. Against path14 at cached-path stage, it has
three modest wins and no losses, zero quality median difference, and
is faster on all 24: 1.173 to 0.137 ms medians, paired -1.037 ms,
p90 -0.849 ms. Programmed ReLU min/clamp reproduces the arithmetic
outputs to numerical precision and alone adds 0.0155 ms warm median.
Audit max 4.55e-13. Gains come from traversing the tree, not replacing
min/max with neural arithmetic. This is a fixed circuit with remaining
ramp logic and iteration, not an end-to-end learned model or speed
claim. Frozen validation uses separate seed 871638, pool 640, exact
hashed script and checkpoint.

### All-depth nuclear-to-fossil tree exchange, frozen seed 871638
24 unseen high-criticality grids, 180--207 zones. Tree correction saves
cost and direct CO2 on 16/24 vs the uncorrected final schedule:
paired medians -EUR 3.64k and -22.50 t; unchanged ENS and market
quantities. Vs cached-path14, tree saves small cost on three and
direct CO2 on two without losses; zero median quality difference.
Stage warm 1.197 to 0.151 ms medians, paired -1.053 ms (-0.916 ms p90);
all 24 faster. Fixed ReLU reproduces all 24 arithmetic schedules to
numerical precision, with +0.0126 ms median relative to arithmetic.
Audit max 4.55e-13. This substantiates a fast residual correction
only, not a new incumbent gap or full-pipeline acceleration. Ordering
the hours can change ramp availability; next test measures whether
an alternative is useful at equal one-pass budget without seeing
MILP outputs. A separate prior-hour neutral transfer opportunity
screen tests a potential discrete-continuous intervention.

### Prior-hour neutral transfer as a shutdown precursor (development screen 871623)
screen_native_prior_hour_shutdown.py counts candidate off intervals
blocked by the shutdown ramp, then requires (i) that the shutdown
threshold is attainable without violating the previous ramp or the
thermal minimum, (ii) an already-on fossil donor at the same marginal
cost with exact single-hour ramp and directional residual path slack,
and (iii) enough independently reachable nuclear/surplus/renewable
headroom each hour. Of 3,206 blocked intervals, 2,583 pass test (i),
1,289 pass through (ii), and 35 across 12 of 24 trees pass the final
screen. The best screened candidate per tree totals 1,198 MWh of
current fossil output. These are counterfactual opportunities, not
realized energy or independent savings: clean availability is
screened by hour, and consecutive actions can compete. A one-candidate
atomic verifier is prepared with exact fallback and common nuclear
tree correction. No training on unverified proposals.

### Nuclear tree temporal order (development 871623)
A replay of four fixed visit orders (chronological, reverse, alternating
parity, and descending aggregate ramp-feasible margin) leaves service
and non-generation decisions identical. Relative to chronological,
reverse yields two cost wins and one loss; parity one win and one loss.
The margin order yields three wins and no losses, EUR 7.18k total,
zero paired median. It equals the best-of-four reference on every case.
All audits pass (max 4.55e-13). This is an outcome-label diagnostic, not
a timing measurement; no useful additional supervised ranking signal
for distinguishing between the best two on these 24 cases, so defer
learning here rather than fitting mostly ties.

### Atomic prior-hour transfer and shutdown: development 871623
benchmark_native_prior_hour_shutdown.py tests the single highest-volume
screened contract per instance. It transfers equal fossil MWh at the
earlier hour, shuts down the target during the contract, replaces the
lost production with surplus/renewables and available nuclear, restores
the original service ledger, and applies the same final nuclear-tree
correction to control and candidate. All 12 screened proposals passed and
lowered cost and direct CO2; 12 other cases had no candidate. Paired
medians -EUR 1.115k and -13.95 t; aggregate savings EUR 191.59k and
807.87 t. No ENS or import/export difference, max residual 4.55e-13.
Extra warm stage median 0.087 ms, p90 0.287 ms, with prebuilt paths and
excluding common tree correction and audit. This is a true compound
edit: the neutral transfer alone saves no fuel and the shutdown
without transfer fails the prior-ramp condition. The frozen one-check
rule is replicated on seed 871639; a distinct cohort is reserved to
collect candidate-level outcomes for a learned residual ranking.

### Atomic prior-hour transfer and shutdown: frozen 871639
24 previously unseen high-criticality grids, 180--211 zones. The
one-candidate rule lowered both cost and direct CO2 on 12 of 24,
with no losses. Paired medians -EUR 988 and -15.36 t, aggregate
-EUR 249.13k and -1,109.14 t. No ENS or market-quantity changes.
Audit maximum 6.82e-13. Added cached-path warm stage median 0.123 ms,
p90 0.269 ms, excluding the common final correction and audit. The
result replicates a limited gain from exact joint discrete and
continuous edits, not a materially smaller gap to HiGHS. Candidate
distillation compares learned residual to raw fossil MWh and
estimated fuel saving less restart charges, at one exact verification
per test instance.

### Distill the one-check prior-hour ranking (train 871631, dev 871623)
The residual neural head is trained on 76 fully verified proposals from
24 distinct training trees (11 with competing candidates) and uses
only eight pre-verification features. Dev has 12 eligible trees, seven
with competing candidates. At one check, ranking by fossil MWh and
ranking by fuel spread net of restart select outcomes of equal quality
on all 24. Against either, the learned rank wins one, loses two and ties
21 in cost: EUR 5,772 less total saving, at zero paired median. Its
aggregate direct CO2 saving is 8.61 t higher, but with two per-instance
losses. The exhaustive shortlisted reference can do better on only
one dev instance, with EUR 9,159 and 49.87 t additional totals. Replay
only; no new milliseconds inferred. Keep physical selection and no
learned holdout promotion. A partly clean candidate stocked by
intertemporal bridges is a separate rule at the same two-check
ceiling as a second strict candidate.

### Independent fixed-hour check for the nuclear tree circuit
test_native_nuclear_tree_maxflow.py generates 1,000 random trees, 2--17
nodes, random current signed flows, supply and fossil decrement bounds.
An independent augmenting-path maximum-flow routine sees directed
capacities C-f and C+f after accounting for orientation. Both the
arithmetic and fixed ReLU circuits match its served volume on all
controls; largest error 1.42e-14 MW. Nodal and directional bounds also
checked. This numerical control is for a single hour with its margins
given and uniform positive savings per MWh. It neither certifies the
24-hour slew-coupled schedule nor introduces a solver in training or
inference.

### Partial-clean shutdown with an intertemporal bridge (dev 871623)
At most two exact checks: the shared first strict prior-hour candidate,
then either the second strict candidate or a partial-clean interval
with clean deficit at most 35% and storage/recovered demand repair.
Five development cases are cheaper and one more expensive versus
two strict checks, zero median and -EUR 87.53k net aggregate; direct
CO2 also has five wins/one loss and -925.81 t net aggregate. Service
and both gross market quantities unchanged; stage +0.048 ms warm
paired median, p90 +0.629 ms (cached paths); audit max 4.55e-13.
Replacing the second strict check can sacrifice a useful incumbent.
Next conservative revision uses a partial-clean edit only in an idle
slot, with the same two-check ceiling; validate frozen seed 871640
after development, not based on withheld results.

### Bridge only in an idle second slot (development 871623)
The native two-check comparator always keeps its second strict
candidate when one exists. The new policy may use an otherwise idle
slot for the partial-clean, intertemporal bridge. Against the capped
strict comparator, four of 24 cases improve, none worsens, 20 tie;
paired medians zero, aggregate EUR 89.44k and 596.73 t direct CO2
saved. Service and market quantities unchanged. Warm added stage
0.025 ms median and 0.617 ms p90, audit max 4.55e-13. Same cap, not
an equal number of realized checks when the baseline's menu is
exhausted. The exact two-slot rule is frozen on separate seed 871640.
A separate archive replay will quantify how much all recent low-carbon
edits move the existing 60-second HiGHS incumbent gap.

### Bridge only in an idle second slot (frozen seed 871640)
24 fresh 181--210-zone critical grids. The conservative policy saves
money and direct CO2 on two, otherwise ties with the strict comparator.
Aggregate gains EUR 18,043 and 136.40 t; paired medians zero. ENS and
gross market quantities unchanged. Additional cached warm stage
median 0.012 ms, p90 0.391 ms, max audit 4.55e-13. This is safe
optionality within the same check ceiling, not a substantive improvement
in the median. Match cumulative effects to archived HiGHS incumbents
before claiming any progress on the 5% goal.

### Cumulative archived reference replay (871630, same 60-s HiGHS files)
benchmark_native_stack_refs.py audits exact replay of the archived
extended and extra-service schedules and layers on nuclear tree
substitution and the safe two-slot prior-hour rule. The 24 signed
median relative gaps to the same 60-s feasible incumbents are
17.674%, 17.674%, 17.365% and 17.348%, respectively. Base-to-stack
median absolute gap falls EUR 4.755m to EUR 4.653m; excluding shortage
penalties EUR 4.316m to EUR 4.213m. Paired median ENS gap remains zero,
direct CO2 gap drops +3327 to +2843 t. Only two incumbents are proven
optimal. The median upper bound on absolute regret declines to
EUR 4.923m, and only one of 23 computable relative certificates is
within 5%. No new solve, timing measure, or solver signal to training.
Useful edits but the amortized scheduling goal remains distant.

### Repeat market storage with cached long routes (dev 871623)
benchmark_native_storage_export_long.py replays charging-before-sale and
sale-before-recharge on one frozen stack. Relative to repeating the
eight-link pass, fourteen links gain on two of 24, zero median and
EUR 46.04k saved total with +47.62 MWh exports. Service, imports,
fossil output and direct emissions do not change; terminal storage
unchanged. Warm added stage relative to the eight-link pass +3.295 ms
paired median and +6.60 p90; +5.49 ms median against no special replay.
Audit max 4.55e-13. Insufficient coverage to retain an unconditional
pass. Keep this as a negative result about spending more time on
export search, not evidence that longer paths are always immaterial.

### Preselected six-family operational-archive replay (72 of 600)
benchmark_native_stack_archive.py uses 12 cases per previously
reported family, chosen by a fixed salted UUID hash before opening
policy results. This is a separate native benchmark population from
the generated 180--211-zone critical tree cohorts. Retain the same
HiGHS reference files (up to 600 s) and operational dispatch audit.
72/72 evolved-stack plans valid, 72/72 ENS below 0.001 MWh. 44/72
HiGHS references proven optimal (by family in table order: 12, 10, 2,
12, 8, 0). Median signed gap old fixed graph -> evolved stack on
those same IDs, and new median warm load-to-audited-plan latency:
Low 1.191 -> 1.191%, 22.9 ms; Medium 23.093 -> 17.592%, 88.6 ms;
High 74.969 -> 42.319%, 288.9 ms; Battery-VRE 6.159 -> 4.139%, 62 ms;
Network operator 36.158 -> 17.237%, 195.2 ms; Mathematician
74.129 -> 39.601%, 282.4 ms. Do not mix the 72-subset medians with
the old full 600 medians. Against matched fixed graph, paired
critical medians -EUR 8.05m/-40,904 t direct CO2 (High) and
-EUR 16.67m/-65,252 t (Mathematician), same median ENS.
All HiGHS120 and most RH methods returned; Pipeline zero returns
on both High and Mathematician in this subset, JEPA 7/12 and 6/12.
Comparisons to successful historical returns are conditional,
and worker-exit time is not the same timer as loaded audited policy.
This shows sizable improvements in hard cases over the old rule,
not parity with the long HiGHS reference on hard families. No new solve
and no archived outcomes used in training or selection.

### Independent minimum-cut certificates on native tree hours (871638)
certify_native_nuclear_tree.py computes two conditional cut values for
each node in postorder: whether that node lies on the source or sink
side of the augmented residual transfer graph. Each edge contributes
the appropriate directed residual capacity only when crossed. The
root minimum is an independently calculated upper bound on the
current-hour transfer; the feasible tree correction provides the
lower bound. It matches on all 576 observed hours (134 with positive
transfer), with maximum difference 1.42e-14 MWh. Replaying all hour
steps reproduces the previous full circuit output. The certificate is
conditional on the fixed surrounding hours, common positive unit
value, and existing commitment and market flows; it makes no claim
about the intertemporal MILP. It is an offline audit only.

### Why the hard archive families remain expensive
forensic_native_stack_archive.py reconstructs the same 12 High and
12 Mathematician stack plans, verifying model, objective, and incumbent
costs from the existing 600-s reference. The paired median excess
net cost is EUR 7.28m in High and EUR 11.27m in Mathematician.
Per-component paired medians, respectively: missing export credits
EUR 4.60m / EUR 6.21m, fossil fuel EUR 1.17m / EUR 3.43m, battery
cycling EUR 0.54m / EUR 1.47m, restarts EUR 0.079m / EUR 0.317m.
Median ENS penalty and imports differences are zero. Component
medians are descriptive, not additive or causal. Two and zero
reference solutions were proven optimal in these subsets. Relative
error is attributable to expensive dispatch and lower market
returns, not chiefly startup charges. This points to coupled
storage/dispatch/market moves, not more startup-only ranking.

### Hydro anticipation before decoding (development, not retained)
benchmark_native_hydro_export_signal.py moves the frozen model's
hydro request toward hours with residual paths to the market node,
then re-runs the same downstream policy. On 24 native development
cases it changes just four plans; all four cost more and export less,
despite two with less direct CO2 and unchanged service. None is
accepted by the full-chain guard. A local forecast of the market path
before balanced dispatch does not by itself assign water well.
Do not promote. Next targeted test cancels cycling by combining
released charging energy with nuclear headroom at the discharge hour.

### Cancel battery cycling to release export energy (development 871623)
benchmark_native_nuclear_storage_credit.py tests reducing an earlier
charge and its matched later discharge, using the released charge for
exports. It compares substitution with already available surplus or
curtailed renewables only, and the same menu with ramp-feasible
nuclear headroom. It preserves terminal storage, hourly ENS, fossil
dispatch, imports and direct emissions, with both transfers limited
to cached paths of at most 14 links. Both variants take zero moves on
24 cases: no difference in any plan metric, maximal audit residual
4.55e-13, and +0.145 ms median warm standalone for the nuclear arm.
Do not distill or validate a zero-action rule. Run
benchmark_native_storage_credit_screen.py to separate the gates and
examine reverse-order charge/discharge opportunities on the same
frozen plans. No MILP labels or solves.

### Why cancel-and-export found no action (same development plans)
At a 0.05 MW threshold, the forward/reverse screens admitted
19,877/13,655 charge-discharge pairs after checking state of charge
and market import/export limits, but just 5/3 had a residual route
from the battery to the market node. All eight were on one network;
none could source the replacement discharge within 14 links.
Removing the 14-link bound on the market route reproduced those
counts exactly. Counts are conditional frozen-plan opportunities,
not independent MWh, not an impossibility proof for joint redispatch.
Next diagnostic attributes the archived HiGHS export gains to
injection inside the frozen plan market-connected component versus
changed flows across its saturated boundary.

### Where the additional HiGHS exports come from (archived diagnostic)
forensic_native_export_cut.py partitions each hour at the first
saturated inward edge from the market node on the frozen stack,
then uses nodal balance to account for the difference in net exports.
Boundary inflow across this cut cannot increase. On the export-gain
hours of 12 High and 12 Mathematician cases, the median market
component has one zone, and paired median boundary contribution
is zero. Within this component, median fossil output differences
are +2,606 / +5,377 MWh, against +3,193 / +5,702 MWh of additional
net exports on those hours; hydro contributes +499 / 0 MWh and
net storage +35 / +30 MWh. These are medians, not additive. This
explains why changing distant batteries at an already saturated cut
does not reproduce the HiGHS export receipts. There is no reason to
promote extra fossil production by itself given the joint CO2 target.
The next cost witness isolates fixed-commitment fossil export at
the market anchor with no changes to flows or service.

### Fixed-commitment fossil export at the anchor (development 871623)
benchmark_native_root_fossil_export.py increases only the anchor
fossil output at existing on-hours, clipped by market capacity and
a forward/backward envelope for startup, shutdown and continuous
ramps. On 24 cases, five saved EUR 2.233m aggregate and exported
1,965 MWh more at the cost of 1,415 tCO2 direct; all five emit more.
Median changes are zero, ENS and imports unchanged everywhere,
and the audit residual is at most 4.55e-13. Standalone warm median
+0.034 ms; the programmed clipping matches exactly and is not
faster in the paired median (+0.0019 ms). This is a cost-only
witness, not a joint improvement and not retained. Next test:
move existing reservoir spill in either time direction at exactly
fixed terminal levels, also evaluating import displacement under
the symmetric local market tariff.

### Market routing of previously spilled water (development 871623)
benchmark_native_hydro_net_market.py reuses the latest frozen stack
and fixes each reservoir's terminal level. It tests same-hour
turbining, advancing release to replace later spill, allowing the
reverse shift when storage space permits, and allowing the same
exchange to reduce imports or switch to exports at symmetric prices.
All arms and fixed ReLU agree on no accepted actions on 24 development
cases. No change in cost, ENS, direct CO2 or market volumes. Maximum
audit residual 4.55e-13; full arm 0.046 ms standalone warm median.
Not retained or distilled. The follow-up verifies whether the
archived HiGHS solution used different terminal reservoir stocks,
an option not available to these terminal-neutral variants.

### All-day commitment and terminal water (archived diagnostic)
forensic_native_hydro_terminal.py checks the same 12 High and 12
Mathematician cases. The median HiGHS solution adds 24 on-hours
at the market anchor in each family. Median paired changes are
+2,831/+5,581 MWh fossil generation at the anchor, and
-10,891/-22,721 MWh elsewhere. Anchor total hydro release and
terminal water differences both have median zero. System terminal
water is greater for HiGHS by paired median 10,288/610 MWh, not
lower. The previous hour-restricted market-side hydro differences
can reflect timing, not terminal stock use. The underlying lever
is joint geographic allocation of thermal commitment, not an
extra fossil export add-on and not mining more reservoir water.
These are non-additive descriptive medians.

### Joint signed fossil relocation test plan (development 871623)
Start from the frozen audited stack. First replace reducible
interior fossil generation with energy otherwise disposed or
curtailed while keeping commitment, hourly service and stores
fixed. This earns only incremental thermal MWh relative to the
current stack. For the market anchor, enumerate one contiguous
new on-block in a baseline off interval (1, 3, 6, 12 hours or
the full interval tail). A forward/backward envelope enforces
the anchor's ramp and startup/shutdown limits. The selected
block spends at most 90 percent of new credit, preserves the
market cap and service, and pays startup costs. The control
uses all new credits to reduce emissions, with no anchor addition.
Compare absolute benefits against the original frozen plan and
the trading-off arm against the credit-only control; no claim
of dominating a strictly lower-carbon plan. The initial local
arm uses same-zone supply only. The interzonal arm uses residual
tree flow; these are development experiments only.

Local-credit result: benchmark_native_anchor_carbon_swap.py found
additional same-zone fossil savings in seven of 24 cases, totaling
142 MWh, 102 tonnes direct CO2 and EUR 21,426 reduction, with zero
median change and no changes to service or trade. The anchor
candidate was never taken; its addition costs 0.064 ms median
standalone warm versus credit-only. Maximum audit residual 4.55e-13.
The programmed branch reproduces the plans but does not add a gain.
A second experiment screens credits across the entire residual tree.

### All-depth carbon budget for anchor starts (development 871623)
benchmark_native_anchor_tree_credit.py replaces otherwise unused
electricity with reductions of fossil output wherever residual
tree flows can deliver it. The saved quantity is incremental to the
frozen plan. Up to 90 percent may fund a new market-anchor block
if feasible and cheaper; the control spends none. On 24 development
cases the full rule saves EUR 1.835m and 801 tCO2 aggregate and
EUR 10,107 and 11.52 tCO2 in paired median, with unchanged ENS and
gross imports; 17 improvements, no regressions versus the frozen
plan, maximal audit residual 4.55e-13. It adds 0.327 ms warm
standalone median. Relative to the all-depth credit-only arm, the
seven new starts save EUR 1.415m and add 880 tCO2 aggregate while
adding 1,222 MWh of exports, so the two variants do not dominate
one another. The fixed ReLU bounds reproduce the decisions without
material warm speed difference. Freeze the exact rule and controls
for new native trees 871641, already prespecified. No learned claim.

### Independent anchor-relocation replication (holdout 871641)
Frozen SHA256 inputs matched before replay. A disjoint set of
24 critical native trees, 181--209 zones, was selected from 640
candidates using the prespecified generator and hash ranking.
Against the frozen stack, the full rule improves 16 cases, ties
8, with EUR 5,606 and 15.04 tCO2 paired median reductions and
EUR 1.744m and 1,360 tonnes aggregate. No ENS or direct-emissions
regression, max audit 5.12e-13, +0.332 ms median warm standalone.
Against allocating all new interior reductions to emissions, the
six starts save EUR 1.250m aggregate but give back 1,031 tonnes
of those savings, while adding 1,334 MWh exports and avoiding
98 MWh imports. This is a joint improvement versus the frozen
stack, not a dominance result versus credit-only. Programmed
clipping exactly reproduces the plans (+1 microsecond paired
median). No HiGHS reference was used on this holdout; this test
cannot certify the 5 percent cost target. Collect independent
rule-derived interval labels (871631) for a matched-check student.

### Distill anchor interval ranking (train 871631, dev 871623)
The 24 training cases supply 250 prescreened intervals awarded
margins by the physical teacher, not by LP/MILP. Regress the
residual from the cheap physical upper bound in log euros,
weighted equally by scenario. At one and two exact checks, the
student and the bound-only ranking both recover EUR 1.415m of
teacher savings on the 24 development cases, with zero wins or
losses over the physical ranking despite different proposals
on two cases. The bound-only choice already recovers the full
teacher objective in a single check on every development case.
In training the residual ranker even gives up EUR 5,858 on one
case, with zero improvements. This scores cached candidate sets,
not actual latency or unconstrained model dispatch. Do not retain
the ranker; benchmark the exact inequality as a pruning rule
instead and preserve the original interval tie-breaking.

### Ramp-feasible uprate versus start (development 871623)
benchmark_native_anchor_credit_uprate.py tests whether to raise
output in the anchor's existing on-hours instead of adding a new
block, with the same 90 percent new-fuel budget. The cost-selected
combined policy chose five starts and four uprates out of 24.
Relative to the starts-only policy, four cases improve, saving
EUR 484,642 aggregate but giving back 166 tonnes of direct CO2
savings, at identical hourly service and +0.017 ms standalone
warm median. Relative to the pre-credit frozen stack, median
savings are EUR 15,259 and 10.46 tonnes direct CO2, with no case
regression and 17 joint improvements. Maximal audit 4.55e-13.
This is a distinct trade-off; freeze before a new validation.

### Exact pruning of the anchor interval selector (871641 replay)
benchmark_native_anchor_exact_pruning.py discards a candidate
when its optimistic market margin cannot improve the verified
incumbent, and checks startup, on-output and ramp limits on the
remaining intervals. Against the full catalogue, it preserves
all plans, including interval tie-breaking, on 500 randomized
controls and all 24 of the independent 871641 policy examples.
It closed full ramp envelopes for 47 of 201 already prefiltered
intervals. Paired warm median selector saving 18.15 microseconds
(p90 saving 12.53 microseconds), faster on all 24; standalone
medians 25.7 to 1.15 microseconds. Programmed clipping matches
and takes 1.10 microseconds median. This is a selector microbenchmark
on already-prepared plans, not a 22x reduction of dispatch latency.
Max audit residual 5.12e-13. Finite interval pruning requires no
learned score and no LP/MILP.

### Anchor carbon relocation vs unchanged 60-s incumbents (871630)
On the separate original 24-case archive, benchmark_native_anchor_stack_refs.py
replayed the earlier safe bridge results exactly, then applied the
frozen interzone carbon-credit variants before reading any reference
files. Median signed relative gaps: 17.348 percent safe bridge,
17.319 percent credit-only, 16.931 percent with anchor starts.
The median absolute gap moved only EUR 4.653m to 4.651m; excluding the
ENS penalty it was EUR 4.213m to 4.070m. Median direct CO2 gap moves
from +2843 to +2831 t and median ENS gap remains zero. Absolute
regret upper bound median EUR 4.915m; only one of 23 computable
intervals certifies within 5 percent. Two incumbents are proven
optimal. No new solve, timing measure, or solver signal to training.
This is small relative-gap progress, not an optimality claim.

### Independent start-or-uprate replication (holdout 871642)
Frozen SHA256 inputs matched before replay, 24 new critical
native trees with 185--209 zones. The combined policy selects
five starts, three uprates and sixteen no actions. Compared
with starts alone, the three uprates lower cost by EUR 418k
aggregate, give back 136 tonnes of previous direct CO2 savings,
and leave service unchanged. Paired standalone warm median
+0.011 ms. Against the frozen stack before credits, there are
20 joint cost and CO2 wins, four ties, no hourly service change;
paired median EUR 11,550 and 13.92 tonnes lower, aggregate
EUR 2.897m and 751 tonnes lower, and +0.344 ms warm standalone.
Maximal audit residual 5.68e-13. Retain the distinct cost/carbon
options rather than suggesting the uprate dominates starts.
No reference optimum on this cohort.

### Whole-horizon ramp closure before routing (development plan)
benchmark_native_joint_ramp_credit.py first routes potential
fossil reductions ignoring temporal ramps, then raises the
proposed trajectory to its least feasible two-pass ramp envelope.
This only removes some hourly demands on the residual tree;
the reduced demands are routable again against the original
plan. It is not necessarily a maximal whole-horizon solution
because the first pass may choose a poor allocation. A positive
synthetic control with a binding uphill ramp recovers 17 rather
than 4 MWh of fuel, exactly matched by the programmed clipping.
Development benchmark pending.

Whole-horizon ramp closure outcome (development 871623): two
joint cost and carbon wins, one regression, and 21 ties relative
to the chronological tree correction. Aggregate cost EUR 1,021
higher despite 29 tonnes less direct CO2, median zero for both;
hourly ENS unchanged, paired standalone latency about 0.098 ms
faster in the median but slower in nine cases. Max audit
4.55e-13, programmed route clipping exact to numerical tolerance.
Do not replace the chronological rule. A separate residual-only
version is ready (test after the nuclear-pair experiment) and
only applies new feasible cuts to the chronological plan.

### Fixed-commitment two-trajectory transfers (development 871623)
benchmark_native_joint_nuclear_pair.py combines donor nuclear
and receiver fossil ramp constraints into lower and upper bounds
on adjacent differences of the transferred amount. Two envelopes
compute the componentwise maximum for a single pair with frozen
line slacks and marginal spread; enumeration of 500 small cases
matches the arithmetic and programmed ReLU exactly. Resources and
paths shared between pairs are not independent; recompute after
each accepted pair. With two pair selections, the joint and
hourly controls yield identical metrics on all 24 development
networks. Both improve three plans after the primary nuclear
tree stage by EUR 6,336 and 44.53 tCO2 aggregate, no service or
trade change. Whole-horizon pair clipping is 0.229 ms faster
than hourly checks in the paired warm median but still adds
0.342 ms to the frozen plan. Audit residual 4.55e-13. No native
quality gain from the new envelope; do not promote as a paper
quality result. Next test: strictly append whole-day renewable
ramp correction to the chronological plan rather than replacing it.

### Append whole-horizon ramp closure only to residual opportunities (dev 871623)
The residual-only pass adds two improvements to the chronological
control on 24 development cases, no losses; EUR 7,902, 29.94 tCO2,
41.58 MWh less fossil output in aggregate and unchanged service
or trade. Median quality changes zero; standalone warm median
+0.135 ms, slower on 23 of 24. A second pass changes no plan.
This is too frequent an extra stage for too rare a gain in the
current policy; do not retain or distill. Next test instead makes
a geographically coherent shutdown proposal before decoding,
with the shared renewable source and residual lines checked
together, not per-unit coverage counted twice.

### Shared surplus screen for upstream grouped shutdowns (development 871623)
benchmark_native_cluster_commitment_signal.py injects one selected
group of two to four nearby zones over one shared window before
running the frozen decoder and safe-bridge tail. An exact common
tree routing check screens against overbooking the same renewable
surplus, and an independent final guard rejects higher cost,
direct emissions, imports or hourly ENS. Of 24 cases, grouped
proposals exist on 16 and 10 survive the final guard. Guarded
aggregate savings EUR 1.942m and 7,523 tCO2, with unchanged
service and market volumes. The largest single case accounts for
EUR 1.809m of these benefits. The singleton control is retained
on seven and saves EUR 317k and 1,170 tonnes. Their guarded
cost heads-to-head are seven wins for grouping, five for
singletons, twelve ties. Raw unguarded groups can increase ENS
or cost. Neither independently measured branch time includes
the cost of evaluating both baseline and candidate for the
guard, so no whole-policy latency benefit is implied. Freeze
unchanged rule for independent seed 871643; run an additional
same-tail comparison against the stronger carbon-credit stack
before promotion. No labels from a solver.

### Independent grouped commitment replication (holdout 871643)
24 new native trees (182--212 zones) were frozen before evaluation.
Groups exist on nine, four pass the final guard, aggregate
EUR 328,284 and 1,276 tCO2 savings against the same no-extra
baseline; 2.74 MWh less ENS. The same one-proposal budget
for singleton shutdowns yields seven guarded improvements, EUR 385,539
and 1,677 tCO2 lower, unchanged ENS. Head-to-head guarded group
wins four, singleton wins six, fourteen ties. The large development
outlier did not reproduce. Grouping by itself is not retained as
a replacement for singleton screening. A posthoc complementarity
diagnostic selecting group if available, singleton otherwise,
would recover EUR 680,879 of a EUR 682,856 posthoc two-candidate
ceiling on this lot, based on the stored single-arm replays.
It is not a measured sequential runtime or a prespecified policy
result. It motivates keeping singleton fallback availability
rather than fitting a group-only network. The stronger common
carbon tail is now being tested with baseline and candidate
cost fully included for the guard.

### Same carbon tail and measured fallback latency (871643 replay)
benchmark_native_cluster_strong_guard.py applies exactly the same
validated start-or-uprate tail to no-extra, singleton and group
branches. Run time covers raw scenario loading, common inference,
baseline rollout, optional candidate and final physical audit;
static topology preparation may be shared. This is warm
end-to-audited-plan latency, not a fresh process. Four group
and seven singleton improvements confirm against the stronger
baseline (EUR 328,243 / 385,539 aggregate cost savings,
1,276 / 1,677 tCO2 savings; respectively 2.74 / 0 MWh service gain).
The paired latency premium is +64.0 ms median for groups and
+190.9 ms for singleton proposals; paired 90th percentiles
+287.3 and +296.3 ms. Early offers should not be turned on
unconditionally on a latency-critical route. Train a small
one-proposal selector on independent physical labels and evaluate
against both group-first and strongest simple physics controls.

### Distill one upstream rollout choice (train 871631, dev 871623)
The student learns whether to spend one rollout on the singleton
or grouped signal, using 29 physically evaluated labels over 24
training cases (eight positive, none from HiGHS). At the same one
rollout budget on development, it saves EUR 1.962m against the
unchanged baseline. A group-first rule with singleton availability
fallback saves EUR 1.969m and wins the only differing outcome by
EUR 6,473 and 32.89 tCO2, also with unchanged ENS. The margin-only
physical comparator is weaker (student EUR 29.8k better), but
not the relevant winner. This is a label replay comparison, not
a fresh latency measurement or a learned action proposal. Do not
advance the selector to validation merely because it beats the
weaker comparator. The physical counterfactual remains the
teacher and guard, not a solver label.

### Direct residual alternative to a second full rollout (dev 871623)
benchmark_native_cluster_direct.py asks whether the upstream group
can be applied to the already-audited final plan. Keep all other
decisions fixed, verify startup and shutdown boundaries, and use
one exact residual tree route check to cover the selected output.
None of the complete groups survives. Allowing a feasible subset
recovers a single one-unit move on the large development winner:
EUR 83,422 and 233.28 tCO2 savings, unchanged service, 1.45 ms
median for the added correction including the proposal screen.
It does not reproduce the EUR 1.81m full-rollout gain; median
cost and service gains zero, audit residual 4.55e-13. This is
not an acceptable fast replacement. Continue by tracing where
within the earlier chain the large deviations arise, and
separately diagnose the cost potential under joint service and
emissions limits using an offline-only solver witness.

### Offline diagnostic under service and carbon safeguards (four archived cases)
forensic_native_guarded_oracle.py samples four cases of 871630 by
preregistered UUID hash and gives HiGHS the complete feasible output
as a warm start. The offline model caps every zone-hour's unserved
energy, total thermal generation and gross imports at the policy's
level. At 30 seconds it retains that start on three, but improves
one by EUR 4.168m, including EUR 3.606m of avoided shortage penalty,
with 423.67 MWh less ENS and 4,579.46 MWh less thermal energy.
No optimum is proven; the unclosed bounds on the other three do
not disprove remaining value. On the improved case hydro moves
substantially into the first hours, with complementary storage
and demand response changes, rather than greater export revenue.
Neither offline solutions nor their constraints become labels.
A separate terminal-neutral hydro-advance rule is tested on
development, not tuned to the solution of this case.

### Where a group signal changes the rollout (selected cases, diagnostic)
forensic_native_cluster_stages.py traces four confirmed cluster wins
in 871643 and four selected development wins. On the largest dev
case c074..., the group changes raw cost by -EUR 734k, +EUR 377k
after the initial cover stage, -EUR 1.858m after adaptive prefixes
and service/storage edits, and -EUR 1.650m after adding the
stronger carbon tail. Its last branch has 138 fewer fossil
on-hours and 9,439 MWh less fossil output, not merely three
direct shutdowns. This is path dependence in later actions, not
a fixed marginal gain from the original three-unit proposal.
On the four holdout wins, initial rollout typically absorbs
a large part of raw savings. Treat these traces as diagnostics
conditional on success, not generalization evidence.

### Terminal-neutral hydro advance for earlier service (dev 871623)
benchmark_native_hydro_advance_service.py tries reallocating
scheduled turbine release from a later hour to a shortage,
replacing the later electricity from unused surplus or optional
ramp-feasible nuclear production. Final reservoir levels,
fossil output, purchases and sales are held fixed; service is
protected zone by zone and hour by hour. On all 24 development
cases, neither arithmetic nor programmed variant makes a move.
The stronger nuclear arm adds 0.032 ms standalone median
warm time. All plan metrics stay unchanged and maximal audit
residual is 4.55e-13. This does not rule out a simultaneous
redesign of other resources, but the specified correction is
not retained. Separately test diversity in the upstream adaptive
contract ordering at identical maximum verification budgets.

### Diversify the adaptive prefix menu (dev 871623)
benchmark_native_prefix_diversity.py changes only order in a
shared candidate catalogue and keeps the original 64/96/128
check ceilings and strongest common carbon tail. Diversifying
by two-hop ancestor and six-hour bucket beats the original
in raw cost on ten, but several have worse direct emissions
or other protected metrics. Applying the strict comparison
gate to completed policies yields six positive matches, EUR
1.571m and 4,187 tCO2 aggregate savings. Raw plans have a
median direct CO2 increase of 19.44t; no unconditional queue
change is accepted. Per-branch warm time is comparable but
does not include running both. The next test splits 128 checks
into original 64 plus alternative 64, selecting the first
guarded low-cost branch before one common tail; audit its final
outcome against the true 128-check control. No solver labels.

### 2026-12-05 09:00 UTC: split prefix budget (development, rejected)

`benchmark_native_prefix_split.py`, output `prefix_split_dev`, 24 fixed
development cases (871623). Against the plain 128-check ceiling, compare
64 plain plus 64 corridor/mixed checks, retaining one short branch before
a single common tail. Both variants raise paired medians by EUR 164,937
and 952.56 direct tCO2, with unchanged median ENS; 2 cost wins and 16
losses, 17 CO2 regressions. Corridor median measured branch-plus-tail time
changes by -1.24 ms, excluding shared preparation; actual check counts
can exceed the plain branch's count despite the shared upper limit.
Maximum audit error 4.55e-13. An ex-post safeguard against the full control
would leave only one EUR 17,583 win and is not an equal-budget policy.
Do not promote or distill. Next: screen terminal-neutral hydro advances
for early transfer and later supply replacement using the full tree.

### 2026-12-05 09:01 UTC: hydro shortage reach screen (development)

`forensic_native_hydro_service_screen.py`, output
`hydro_service_screen_dev`: 24 cases, 8759.01 MWh summed base ENS.
Before the final hour, 164 zone-hours in 14 cases with at least 0.03 MW
unserved; all coincide with a terminal-neutral ordinary-hydro advance
somewhere, but none receives at least 0.03 MW through its residual tree,
even with unrestricted path lengths. This screen holds the other
generation and flows fixed apart from the transfer; it is not a bound
on jointly rescheduled supply. No direct feasible correction to distill.

### 2026-12-05 09:11 UTC: full six-family archive replay

`benchmark_native_best_archive.py` and `plot_native_best_archive.py`;
output `native_six_families_best_v2`. Same 600 archive UUIDs and hashes.
Frozen bridge plus carbon-budget start or uprate, no solver/labels in
the method. Reference HiGHS up to 600 s (383 optima); four comparators
from unchanged budget-120s replication zero. All 600 plans valid, 594
with ENS <0.001 MWh. Median gap Low/Medium/High/Battery-VRE/Network
operator/Mathematician: 0.96/16.87/29.94/6.26/17.20/31.75 percent.
Warm load-to-audit medians 21/86/312/71/198/285 ms, not comparable to
process-exit latency at the same measurement boundary. Against historical
HiGHS at 120 s, paired median direct CO2 +6954 and +14357 t on High and
Mathematician respectively; median paired ENS 0 and -513 MWh. No optimum
parity claim. PNG and per-case CSV delivered once in the user's DM.

### 2026-12-05 09:16 UTC: fixed-denominator archive coverage

`summarize_native_archive_coverage.py` reproduces coverage_thresholds.csv
from the 600 finished archive rows without new solves. Hybrid counts
within 5% of the feasible reference across Low/Medium/High/Battery-VRE/
Network operator/Mathematician: 78/3/1/46/1/0 out of 100 per family,
identical to confirmed counts by available lower bounds. Joint with
ENS <0.001 MWh: 78/3/1/45/1/0. Usable lower bounds 100/91/16/100/70/6;
common valid cost comparisons 100/79/6/81/32/9. Draft appendix updated;
no change to delivered graphic or scenario CSV.

### 2026-12-05 09:25 UTC: seven-deadline archive profiles

`extract_native_budget_archive.py` and `plot_native_budget_archive.py`;
output `native_six_families_deadlines_v1`. Repetition zero, corrected
sealed operational-exit archive, 600 cases times 7 deadlines × 4
historical methods, complete record coverage. The hybrid is a warm
latency filter on the same plan, not a series of fresh runs.
Coverage on 600 cases at 1 s: 600/600 warm hybrid and 0 each historical.
At 2 s HiGHS/RH-MO+LP/Pipeline/JEPA: 39/15/0/9; at 5 s 132/124/45/99.
High HiGHS coverage 17/99/100 at 10/30/60 s; conditional gap
91.90/46.96/0.79%, versus 29.94% on all 100 for the hybrid.
No newly solved reference and no matched cold-speed claim.


### 2026-12-05 09:43 UTC: historical timing boundary verified

The historical supervisor takes READY after independent preloading,
starts the budget clock before sending the scenario request, and stops
only once the process tree exits. The worker starts no scenario read
before READY. The hybrid records already-warmed load-to-audited-plan
times without process shutdown. Both exclude preload, but their final
boundaries and degree of warm-up differ. The cold-process diagnostic is
a separate measurement and should not be substituted into that chart.
### 2026-12-05 09:55 UTC: fresh-process latency, frozen six-family hybrid

Two hash-selected cases per family, two new interpreter starts per case.
All 24 runs reproduce archival grid metrics and pass the audit. Parent
spawn-to-exit median 41.688 s, range 38.387--45.936 s. None within 30 s;
24/24 within 60 s on this setup. Disk and OS cache not flushed, and no
comparison to cold historic workers. This does not revise the after-
preload deadline chart. The next test separates the first scenario and
process shutdown using a READY handshake, still without any solver.

### 2026-12-05 10:05 UTC: READY to first audited plan and process exit

Same 12 archived cases as the cold check, one fresh process per case.
Preload median 24.23 s. After READY, before revealing the case, median
17.88 s to clean exit (16.45--21.86 s); median 5.14 s (4.81--5.45)
to the first validated plan including the scenario hash check. The
observed disappearance of the process dominates the time after the
plan is available. All costs, ENS and direct CO2 reproduce the archive.
0/12 inside 10 s and 12/12 inside 30 s under this single-process proxy
for the historical boundary; no hard cutoff/campaign rerun, no previous
scenario is used to warm compilation. Separate from persistent use.
Next: test a complementary start/uprate under the same new fossil credit.

### 2026-12-05 10:07 UTC: complementary use of the same anchor credit (development)

On the 24 development trees, trying to spend remaining carbon credit
on an uprate after choosing a start (or vice versa) made no additional
change. The initial policy picked 5 starts, 4 uprates and 15 neither.
Cost, ENS, direct CO2 and exchanges were identical. Median extra stage
time 0.010 ms; max audit error 4.55e-13. No distinct behavior to
distill. Next: reverse-hour residual pass for new fuel savings.

### 2026-12-05 10:11 UTC: second all-depth carbon-credit pass (development)

`benchmark_native_anchor_credit_repass.py` applied a final chronological
or reverse-chronological substitution pass after the frozen anchor rule.
On 24 development trees both orders improve the same 2 cases, with
aggregate EUR 7902 and 29.94 direct tCO2 savings, unchanged ENS and trade.
Median quality effects zero; reverse adds 0.285 ms median correction time.
All plans audited (max residual 4.55e-13). No gain from reversing order;
do not promote the second full pass. Next: test a sparse exact prescreen
that repeats only thermal hours adjacent to a material ramp-slack change,
or select a stronger target if new evidence points elsewhere.

### 2026-12-05 10:29 UTC: sparse ramp-neighborhood replay

`benchmark_native_anchor_credit_sparse.py` reproduces the full second
forward pass, including all plan arrays at tolerance 1e-8, on all 24
development scenarios. Visits median 5.5 hours of 24, mean 7.54,
skips the entire pass on seven. Paired correction median is 0.176 ms
faster than the full second pass (22 of 24), but 0.196 ms slower than
no second pass. Retains only the two small development quality gains.
Frozen separate 24-tree validation seed 871644 before observing outcomes.

### 2026-12-05 10:37 UTC: sparse pass held out

24 previously unseen critical trees (seed 871644, 180--210 zones).
Sparse plan arrays equal full chronological replay on all 24 at 1e-8;
3 improve versus the frozen single pass, EUR 3970 and 21.66 direct
tCO2 total, medians zero, ENS and trade unchanged. Max audit 6.82e-13.
Sparse saves 0.102 ms median versus the full repeat (19 faster), but
adds 0.255 ms versus the single pass on all 24, so not promoted.
No rule-quality gain to distill relative to the full correction.
Next: decompose remaining cost differences across the 200 High and
Mathematician cases of the frozen archive, including a same-service
subset, without a new solve or any use of HiGHS labels by the network.

### 2026-12-05 10:39 UTC: updated matched cost decomposition on 200 archived cases

`forensic_native_best_archive.py` reproduces the frozen current hybrid
on all 100 High and 100 Mathematician cases and independently audits the
cost, then compares component by component to the archived 600-s HiGHS
reference. Both methods have ENS <0.001 MWh in 98 cases per family.
On this subset, paired median hybrid excess cost is EUR 7.967m (High)
and 13.210m (Mathematician); missed export credit components EUR
4.325m and 7.161m, thermal fuel EUR 1.387m and 3.577m, battery cycles
EUR 1.019m and 1.234m, starts EUR 0.100m and 0.306m. Setting both
plans' export revenue to zero with no redispatch leaves paired median
gaps of EUR 3.346m and 6.053m. This accounting sensitivity is not a
counterfactual new optimum; component medians do not sum. Only 16
High and 6 Mathematician reference plans are labelled proven optimal
in the full 100-case cohorts. No solver used by model or retraining.

### 2026-12-05 10:47 UTC: cancel cycles with clean replacement and unchanged trade

On 24 development trees, applying `benchmark_native_cancel_clean_swap.py`
after the frozen anchor rule saves median EUR 27,033 and 398.6 MWh of
storage throughput; 20 improve, none regress versus frozen. Lower cost
does not imply less CO2: paired median direct emissions and ENS unchanged,
as are terminal storage and commitments. Median correction adds 10.85 ms
(excludes shared path preparation and audit). Compared to the same
cycle cancellation using only curtailed wind and solar as replacement,
the expanded rule saves median EUR 16,125, wins 16 cases, loses one,
and takes 3.91 ms more. Max audit 4.55e-13. Freeze 871645 before unseen
validation; train/fixed-weight comparison only if the result warrants it.

### 2026-12-05 10:54 UTC: clean cycle replacement held out

On 24 unseen 181--208-zone trees (871645), the frozen rule improves
19 against the current hybrid: paired median EUR 24,242 and 297.1 MWh
of cycling saved, total EUR 1.149m; ENS unchanged, median CO2 unchanged
(total -11.96 direct t in two cases). Additional stage 9.30 ms median.
Against the four-link VRE-only variant there are 16 cost wins, no
regressions, median EUR 5,875 and 78.83 MWh saved and 3.60 ms extra.
Max audit 5.68e-13. Retain as a cost/latency trade-off, not unconditional.
Started distillation on 24 separately seeded 871631 cases using only
rule gains, then 16-zone cap against a physical score on 871623; fixed
ReLU clamping arm isolates programmed weights. No new solve.

### 2026-12-05 11:00 UTC: storage cancellation zone distillation

Trained seven-input MLP on 4686 zone examples across 24 separately
seeded trees (871631), of which 197 realized a positive gain under the
full clean cancellation rule. No solver or labels. At equal 16-zone cap
on 24 development trees, student and physical ranking produce identical
cost/ENS/direct CO2/cycling on all cases, with student +0.204 ms median
stage cost. Full teacher wins seven cases, EUR 38,496 aggregate beyond
the capped physical or learned rule. Both use common physical execution
and audit. Fixed ReLU min cell reproduces plans numerically versus both
ordinary-arithmetic arms; median -0.008ms (physical) and -0.050ms (student)
are small/variable stage differences, no end-to-end speedup claim.
No learned promotion; try exact physical prescreen without cap.

### 2026-12-05 11:05 UTC: exact storage cycle pre-screen (development)

`benchmark_native_cancel_clean_screen.py`, 24 dev. Skip an entire late
storage discharge search when it has no earlier charge or when no clean
donor can reach it at the smallest individual exchange size on any valid
earlier charge. Recomputed on the live plan; potential supply upper bound
ignores cost but includes directional line room. Reproduces all 24 full
uncapped correction arrays to 1e-8. Warm median stage 7.642→0.340 ms,
paired savings 7.246 ms, all faster; same EUR 27,033 median and ENS/CO2.
No total-model 22x claim. Freeze 871646, 24 new trees.

### 2026-12-05 11:09 UTC: independent validation of exact storage screen

On 24 unseen 183--210-zone trees (871646), all screened plans match
the full uncapped rule to 1e-8, max audit 4.55e-13. Median correction
time 5.674→0.217 ms, paired median -5.345 ms, faster on all 24. Versus
current frozen policy, saved EUR 5601 and 73.90 MWh cycling median,
16 cost improvements, no regression, EUR 739278 total. Direct CO2,
ENS unchanged; added 0.217 ms stage not full pipeline. Keep screened
four-link rule as low-overhead variant, not median 5% progress claim.
Next development experiment widens route limit to 8 or 14 with the
same search and compares unconditional versus sequential 4 then 14.

### 2026-12-05 11:14 UTC: extend clean replacement routes (development)

`benchmark_native_cancel_clean_long.py`, 24 dev. Up to 8 links instead
of 4 improves 21 cases, paired median EUR 54,658 and 766.56 MWh less
cycling, unchanged ENS and median direct CO2, +1.732 ms correction.
14 vs 4: EUR 57,018 median, +12.348 ms. Sequential 4 then 14: EUR
57,736 median vs 4, +6.757 ms. Staging saves 2.826 ms median versus
14 directly and wins eight cases with zero median quality increment.
No path-building or whole-plan timing claim. Freeze 871647 before
validation; 8-link is the favorable speed/cost compromise in dev.

### 2026-12-05 11:20 UTC: longer storage routes validated

On new 24 trees (871647, 183--210 zones), screened 8 links vs 4 wins
22, no losses; median EUR 47,330 and 600.07 MWh cycling saved,
unchanged ENS and median direct CO2 (-101.05 t aggregate across four),
+1.176 ms median stage. 14 vs 4 saves EUR 53,867 med at +9.282 ms;
4 then 14 EUR 54,892 at +4.255 ms. The latter has 5 wins and one loss
against 14 directly. Audit <=4.55e-13. Adopt 8 as next comparator;
retain longer variant on the frontier, not unconditional. No end-to-end
claim yet. Try reverse discharge/replenishment at the same 8 links.

### 2026-12-05 11:27 UTC: reverse order storage cancellation (development)

`benchmark_native_cancel_clean_reverse.py` compares charge then discharge
and discharge then replenishment at eight lines. Reverse-only cuts median
EUR 38,041 vs no correction, but forward alone EUR 115,579. Appending
reverse to forward gives 17 wins, no losses, EUR 3424 median and EUR
236681 total, 40.30 MWh median cycling avoided, no ENS/median CO2 change;
+26.83 ms median correction. Terminal levels unchanged, audit 4.55e-13.
Proposed exact clean replacement precheck before advancing the reverse
pass: test whether full trajectories remain identical.

### 2026-12-05 11:35 UTC: screen reverse battery moves (development)

`benchmark_native_cancel_clean_reverse_screen.py` matches the full
forward+reverse plans to 1e-8 on all 24 development trees. Equivalent
prescreen considers early clean donor reaching the withdrawal at least
at epsilon times the efficiency-adjusted ratio. Recomputed live before
searching possible late charging donors. Paired stage savings vs full
22.170 ms, faster on all 24, and only +0.626 ms vs forward alone.
Retains EUR 3424 / 40.30 MWh paired med savings and 17 cost wins; ENS
and med direct CO2 unchanged. Frozen independent validation 871648.

### 2026-12-05 11:43 UTC: screened reverse battery pass held out

24 unseen native 184--211-zone trees (871648). Screen preserves all full
reverse-addition schedules to 1e-8, max audit 6.82e-13. Relative to the
eight-link forward-only rule: 12 cost wins, no regressions, EUR 472 and
7.36 MWh cycling median savings, EUR 176528 aggregated, no ENS/median
direct CO2 change. Screen adds +0.416 ms median vs forward, instead of
+23.56 ms; paired -23.22 ms vs unfiltered repeat, faster on all 24.
Started matched archive 72-case replay, including fresh 8-link path
preparation plus complete audit in the timings, no later solver calls.

### 2026-12-05 11:47 UTC: paired 72-case archive repayment replay

`benchmark_native_best_cycle_archive.py` compares current hybrid, 8-link
forward only, and both screened cycle directions on the prespecified 12
cases per six families. On High, both vs current saves EUR 203590 median
(+9.51 ms paired warm load-to-audited plan, includes fresh 8-link path
setup); on Mathematician EUR 335505 (+8.71 ms). All 24 improve on cost,
no change in ENS or median direct CO2; aggregate direct CO2 reductions
75 and 16 t. Gaps to fixed feasible HiGHS600 med 42.32→41.14% High
and 39.60→37.33% Math, 2 and 0 proved references. This is a fixed
72-case slice, not the previously delivered 600. Started quality-only
replay of all 600 with the same rules; don't combine its clocks with
the measured 72-case latency.

### 2026-12-05 11:53 UTC: 600-case replay with both battery directions

`benchmark_native_best_cycle_full.py` reproduces all 600 archive IDs
with the frozen screened eight-link forward/reverse correction. It
reuses the audited 72 paired rows and independently audits the other
528. No new solve; unchanged HiGHS600 references and evidence of
optimality. Valid 600/600 and ENS <.001 MWh still 594/600. 391 cases
have lower cost, none higher. High wins 97/100, median EUR 207552;
Mathematician 99/100, median EUR 337130. Gaps 29.94→29.21% and
31.75→30.64%. Direct CO2 med unchanged by family, small aggregate
reductions (421t High, 139t Math). Warm end-to-end measurements still
from the paired 72 trial, not the quality-only continuation. No new
figure sent. Next test puts prospective market price into the initial
root commitment proposal while applying the same final service guard.

### 2026-12-05 11:57 UTC: market-aware root commitment seed (development)

`benchmark_native_market_root_preview.py` inserts one profitable root
commitment episode in the initial proposal, before the same learned
stack and both storage corrections. On 24 development trees, 15
plans change with lower cost but all 15 increase direct CO2; no
changed plan passes the final protection guard. Median unconstrained
cost improvement EUR 1.200m, export +1358 MWh, direct emissions
+853t, median ENS unchanged. Aggregate +53.0 GWh exports, +52.7 GWh
root fossil, +36.3 kt direct CO2. Cost-only sensitivity is not a
proposed operating policy. Reject and test only clean residual export
after the battery passes instead.

### 2026-12-05 12:03 UTC: residual clean export around the storage passes

`benchmark_native_cycle_export.py`, 24 dev. The all-depth residual
use of wind/solar/overgeneration, already spilled hydro water, and
ramp-feasible nuclear produces no change in cost, ENS, CO2 or exports
on any case, either before or after battery-cycle correction. Median
full warm time +4.62 ms before and +2.39 ms after; no branch retained.
Start factorial learning ablation on the fixed 72-case archive subset.

### 2026-12-05 12:08 UTC: factorial learning ablation of the current hybrid

`benchmark_native_learning_ablation.py` compares both learned rankings,
initial local-edit ranker only, temporary shutdown ranker only, and the
same search with both rankings physical on the fixed 72 archive cases.
Same candidate ceilings, dispatcher, later physics, battery passes,
and audit. Both-learned reproduces per-case archival quality exactly.
Both vs physical: med -EUR7158, 41 cost wins/23 losses/8 ties;
aggregate -EUR4.505m; p90 +EUR 99705. Pooled median gap 17.58→17.40%,
ENS unchanged, direct CO2 median unchanged but 27 lower/25 higher;
warm end-to-end +2.63ms median. High (12) med -EUR9997, +301t direct
CO2, six cost wins/six losses. Mathematician (12) med -EUR298275,
-561t, ten wins/two losses. Initial ranker alone med -EUR1636 across
all and shutdown ranker alone zero; interactions not additive, do
not turn these into a universal learning fraction. No training labels
or new reference solves.

### 2026-12-05 12:16 UTC: learning ablation across all 600 archive cases

`benchmark_native_learning_ablation_full.py` reproduces the four arms
on all 600, reusing 72 audited cases, same budgets/constraints. Both vs
physical: median -EUR1311; 312 lower/220 higher/68 ties. Pooled median
reference gap 16.78→16.71%. Gross net difference over 600 -EUR18.532m,
direct CO2 total -18.545kt and median zero. There is more ENS on two
cases (14.993 MWh High and 0.024 MWh Medium), total +15.018 MWh. 247
cases lower cost without worsening total ENS or direct emissions.
High 52/47/1, median -EUR10689/+54.97t and gap 27.74→29.21% (the
median of ratios differs from paired absolute EUR differences). Math
52/46/2, med -EUR3690/-73.04t, gap 30.71→30.64%; the strong 12-case
saving does not generalize to that family's median. Low med -EUR15254,
Battery-VRE -EUR755, Medium 0, Network operator +EUR901. This is a
quality-only replay; paired 72-case runtime reported separately.

Symmetric attribution of aggregate cost effects (no new solves):
average each ranker's standalone gain and its marginal gain after the
other ranker. First/second: EUR 8.329m / 10.202m out of the summed
18.532m across these 600 cases. The interaction on the unsplit scale is
+EUR 2.860m, before distributing half to each. In High the first's
attribution is negative EUR 1.673m and the second's positive EUR 3.406m.
These are contributions to cumulative incremental economic savings on
the fixed benchmark, not proportions of whole hybrid performance.
Frozen new extreme cohort 871649 for four-arm robustness.

### Prospective extreme factorial and ex-post routing ceiling (Dec 5, 12:32 UTC)

Frozen seed 871649: 24 native extreme trees, 183--210 zones, four arms,
three repeats with rotated order, first repeat dropped for warm timings.
All 96 plans passed independent audit, max residual 5.12e-13. Both vs
physical: paired cost median -14,919.54 EUR (15 wins, 8 losses, 1 tie),
p90 +189,983.94 EUR; direct CO2 median -197.91 t, p90 +484.80 t;
ENS median zero, +94.73 MWh summed with five regressions and three
improvements. Neither ranker alone has a nonzero median cost effect.
Warm end-to-audit change median -29 ms but p90 +892 ms; not a stable
speedup. Results in learning_ablation_blind_871649/results.

diagnose_native_ranker_routing_ceiling.py retrospectively picks the
lowest-cost audited arm with no higher *total* ENS or direct CO2, where
the reference is itself eligible. Relative to both, savings on 229/600
archived and 5/24 new extreme cases, zero median in both; total EUR
29.633m / 0.491m. Relative to physical, 312/600 and 11/24 with new extreme
median zero. This uses all four observed candidate plans and is neither
a one-pass gate nor a runtime result. Do not spend a new full campaign
on a scenario-level switch alone; seek a generator that can produce
new, guarded physical moves beyond reranking the same menu.

### Charge-only clean substitution (development 871623, Dec 5 12:41 UTC)

New move on the frozen learned hybrid (both learned rankings and
all current corrections). Cancel a of booked charging supplied by
reducible thermal output at hour o, add a*rho^(n-o) of charging at
hour n from curtailed wind, solar or power otherwise disposed.
Equal storage state from the later of the two hours onward, identical
discharge at all hours and identical terminal SOC. Check the
intermediate upper stock bound when advancing charging and lower
bound when delaying, both directed path margins (eight links),
charge power, no simultaneous discharge, fossil technical minimum
and adjacent-hour ramps. Update curtailment and generation together;
take only positive predicted cost savings and keep every zonal/hourly
ENS value fixed. No LP or labels. Scope: one chronological pass and no
reshifting newly booked MWh. Benchmark script
benchmark_native_clean_charge_shift.py runs on the separate development
set 871623, measures paired warm load-to-audit and logs MWh replaced.
First audited case: 4 moves and EUR 5,725 savings. Validation and
distillation decisions await the complete development result.

### Charge-only clean substitution: development result (Dec 5, 12:50 UTC)

On all 24 development trees 871623, the audit maximum was 4.55e-13.
Compared with the unmodified learned hybrid: 21 cost and direct-CO2
wins and 3 ties, paired medians -19,243.72 EUR and -73.47 t; median
102.04 MWh of thermal generation displaced. No changed ENS in any
zone-hour. Paired warm load-to-audit median overhead +14.68 ms,
p90 +247.10 ms, so the end-to-end overhead is noisy and not a
speed improvement. Results: clean_charge_shift_dev_871623/summary.json.
Freeze the same code and learned checkpoint before generating
24 fresh native extreme cases using seed 871650, pool 640. No
promotion or learning claim before validation. Follow with exact
screening and a teacher trace if the gain survives.

### Charge-only clean substitution: frozen validation 871650 (Dec 5, 13:01 UTC)

24 newly generated critical trees, 181--211 zones, floor 0.45508,
all audits passed, maximum residual 5.97e-13. Relative to the
unchanged learned hybrid: median -27,746.70 EUR and -84.71 t direct
CO2, 19 joint gains and five ties, zero zonal-hourly ENS changes.
Median 117.66 MWh of thermal output displaced. Warm end-to-audit
paired median -14.05 ms, p90 +89.70 ms and 12 faster/12 slower;
no demonstrated speedup. See clean_charge_shift_blind_871650/results.
This is a solver-free physical improvement on top of a learned
baseline. Next test an exact clean-source availability screen on
development before studying distillation.

### Charge-only prescreen and distillation setup (Dec 5, 13:11 UTC)

On the 24 development inputs, the exact clean-source prescreen
reproduced every resulting array, move count and objective value.
Paired warm correction-only change +0.046 ms, 9 of 24 faster, with
path preparation shared and 32 alternating measurements per case.
Keep the unmodified physical teacher.

Distillation V1: chronological teacher records accepted EUR per
zone/storage type/old hour/new hour on disjoint 871631. Each teacher
plan and the equivalence of the instrumented decoder with the frozen
teacher are independently checked. A 12-32-16-1 MLP fits log savings
with deterministic positive oversampling. Both the student and
physical comparator nominate exactly up to 64 pairs from the same
feature rows; nominations alone enter a common arithmetic execution
mask in chronological order, not the complete teacher. Compare full
teacher plus the physical shortlist with solver-free end metrics,
then separate any weight programming from these learned ranks.

### Charge-only distillation V1: matched nomination budget (Dec 5, 13:40 UTC)

Solver-free teacher traces yielded 112,011 eligible training pairs,
including 503 with positive realized gains (24 train grids, seed 871631).
On all 24 development grids (seed 871623), at up to 64 nominated pairs,
the student versus the physical score saved a paired median EUR 409.43
and 1.80 t of direct CO2 (13 wins, 11 ties), with identical zonal-hourly
ENS. The correction stage added median 1.45 ms, p90 10.49 ms; this
includes path generation, features and execution, but not the frozen
base or audit. The unrestricted teacher was cheaper on 11 grids and
slower on none: student minus teacher paired median EUR 0, p90 EUR
31,117.63, and median latency +10.42 ms. Aggregate recovered savings
relative to the base were 77.63% of the teacher (not a typical-case
percentage). No promotion from development. Compare fixed caps
on the same masks and assess stronger deterministic shortlists.

### Fixed charge caps: programmed decoder (Dec 5, 13:48 UTC)

Analytical ReLU weights replace elementary min/max primitives, not the
nomination, path search or chronological pass. With identical masks and
32 paired alternating warm decoder-only repeats, every plan matched to
5.68e-14 in the saved arrays, all independent audit residuals at most
4.55e-13. Median changes were +0.00875 ms on the distilled mask and
+0.00932 ms on the deterministic mask (0 of 24 faster for either).
No speedup and no reason to promote this implementation. Next diagnose
whether shortlist misses occur at expensive teacher moves, before
changing either ranking model.

### Nomination diversity: clean-charge shortlist diagnostics (Dec 5, 14:00 UTC)

Teacher trajectory had 496 realized positive pairs, all initially
eligible. The physical and learned top-64 intercepted 154 and 248
teacher pairs and covered 50.37% and 70.80% of trace-assigned value,
respectively. This is not a ceiling: omitting a move alters subsequent
capacity and stock. Prefer distinct (device, old hour) and (device,
new hour) simultaneously before backfilling the original order. On the
same 24 dev grids, the physical shortlist rose from 8.5 to 64 distinct
old endpoints in median, saving EUR 173.32 relative to physical top-64
(19 wins, 2 losses), median 0.27 t direct CO2 saved, +0.384 ms in the
ranking/decoder-only segment. No ENS changes. Against physical diversity,
the diversified student cost EUR 271.78 more in median and was dearer on
18 cases, cheaper on three; +0.59 t direct CO2, +1.79 ms ranking and
decoding, same ENS. Aggregate realized savings versus base were EUR 1.212m
for physical diversity, EUR 1.163m for the diversified student and
EUR 1.332m for the full teacher. The development result favors improving
the physical comparator. Frozen independent validation 871651 pending.

### Nomination diversity: independent native validation 871651 (Dec 5, 14:10 UTC)

24 newly generated critical transport trees (183--208 zones, floor
0.45508), with ranking code and weights frozen before cohort generation.
Physical diversity vs physical top-64: 15 cost wins, one loss, median
-30.29 EUR and zero median direct CO2 change (10 lower, two higher).
Zonal-hourly ENS unchanged, maximum independent audit 5.97e-13.
The diversified student was EUR 26.87 dearer in paired median, with
two wins and 14 losses vs diversified physics, equal median direct CO2
(3 lower, 11 higher). Aggregate savings were EUR 711,921 for physical
diversity, EUR 676,772 for learned diversity and EUR 780,473 for the
unrestricted teacher. Full warm correction-stage overhead relative to
the unrestricted teacher: +10.53 ms physical diversity and +11.97 ms
learned diversity, neither faster on any grid. Ranking and feasibility
are not the bottleneck to solve with a distilled shortlist here.
Evaluate whether zero labels reflect trajectory choices or absence
of a standalone opportunity in otherwise identical initial states.

### Frozen shortlist replay 871651 (Dec 5, 14:10 UTC)

24 independent critical trees, 183--208 zones, floor 0.45508.
All variants audited, residual at most 5.97e-13; no change in zonal-hourly
unserved energy. Diversified physical versus physical top-64: EUR 30.29
median savings, 15 wins, one loss, 8 ties; zero median direct CO2,
10 improvements and 2 regressions. Diversified student versus
diversified physics: median +EUR 26.87 (14 worse, 2 better and 8 ties),
zero median direct CO2 (11 worse, 3 better), identical ENS. Cumulative
savings were EUR 711,921 / 676,772 / 780,473 for diversified physical /
diversified student / full teacher. Warm correction including path
and feature setup was slower than the full teacher on all 24 for both
diversified arms (median +10.53 / +11.97 ms; paired phase medians).
Do not promote a learned shortlist. Since changing which moves are
considered can occasionally beat the chronological full teacher,
next isolate order dependence without pruning or learning on development.

### Clean-charge order ablation (Dec 5, 14:21 UTC)

On development seed 871623 only, descending destination hour improved
20 of 24, worsened one, and saved EUR 72.94 in paired median relative
to the original rule, with unchanged hourly service. It raised direct
CO2 on one grid. Reversing both hour loops had the same median saving
but four carbon regressions. Decoder-only median time changes were
under 0.1 ms. Even retrospective choice among four schedules, requiring
no higher direct CO2, retained just EUR 72.94 median and EUR 16,707
aggregate savings with no demonstrated latency benefit. Keep original
order, no reason to distill this small effect. Refocus on a structural
cost lever rather than adding a second storage scan.

### Why hard-family fuel remains high: commitment floors (Dec 5, 14:27 UTC)

Offline-only comparison on a hash-fixed 12 High and 12 Mathematician
instances from the 600-case archive (best_v2 without the later charge
experiments). Both plans have ENS below 0.001 MWh in all 24. Free
all continuous controls but ignore even the nodal balance: keeping
the hybrid commitments and ramps still imposes a daily lower bound
on its fossil production. This bound exceeds the 600 s HiGHS incumbent
on 11/12 in each family (2/12 proven optima in High, 0/12 in Math).
Median signed fossil gap: 11,197 / 24,493 MWh; median nonnegative
global lower bound on residual fossil gap: 4,825 / 23,390 MWh.
The paired ratio among cases with positive gap (11 High, 12 Math)
is 70.90% / 92.07% in median. These are lower bounds on fuel reduction
limits, not attribution of total cost or proof that a particular
shutdown works. The pointwise diagnostic reports no median incremental
ramp floor relative to the minimum output imposed by online units.
Full 200-case census started, reusing 24 archived diagnoses.

### Commitment-floor census, 200 hard archive grids (Dec 5, 14:30 UTC)

The full census confirms the structural diagnosis. Keeping the strongest
archived best_v2 hybrid commitments fixed gives a thermal floor higher
than the HiGHS 600 s incumbent on 70/100 High and 91/100 Mathematician
cases (16 and 6 certified optima). Restricting to the 98 grid-days per
family with both ENS below 0.001 MWh: 68/98 and 89/98 at a higher floor;
median residual gap lower bounds 4913 and 14573 MWh/day. Among those
with positive fossil gaps (88 and 92 grid-days), paired median at least
59.47% and 85.23% of that gap cannot be closed by continuous redispatch.
Pointwise medians in both classes have no incremental ramp floor above
the minimum-output constraint. This neither assigns the same fraction
of total net cost nor asserts profitable ENS-preserving shutdowns
exist. Archive reference is evaluation-only. Prioritize a wider
solver-free commitment move with coupled energy coverage on development,
and compare with the all-interval tree-cover control (not an old 3/6/12
menu). Add distillation only if a new audited rule improves that control.

### Wider fallback for coordinated shutdowns (Dec 5, 14:50 UTC)

On the 24 development trees 871623, fixed initial hybrid, 128 existing
instantaneous-cover attempts, then 64 checks in the same ranked queue.
The four-link bridge reproduces the previous combined storage/DR rule
exactly. Changing only the reach of storage/DR from 4 to 8 links
saved paired median EUR 45,246 and 544.32 t direct CO2, holding every
zonal-hourly ENS and terminal storage/DR value fixed. Cost 16 wins,
7 losses and one tie; carbon 17 lower, four higher. Stage-only warm
median +2.71 ms, p90 +13.35 ms. The 14-link arm was weaker on costs
than 8 and added median 17.05 ms versus 8. All audit residuals at
most 4.55e-13. Do not replace the four-link queue outright. Next
retain the entire accepted four-link plan and extend only afterward,
at the same added verification budget for an additional 4- vs 8-link
pass including retiming candidates. This avoids sacrificing earlier
good commitments to greedy order. Distill only after a stronger
audited physical comparator.

### Retain first-pass shutdowns, then widen reach (Dec 5, 14:56 UTC)

All 24 development cases, same frozen learned base and cover, same
initial 4-link/64-check plan, then regenerate the candidate menu and
check up to 64 additional windows. Relative to stopping after the
initial plan: extension at 4 links yields median EUR 453,955 and
1859.83 t direct CO2 saved (19 wins, 5 ties), +28.52 ms median
added stage. At 8 links: EUR 461,282 and 2022.14 t direct CO2
saved (20 wins, 4 ties), +29.46 ms median. Matches ENS by zone
and hour and terminal SOC and DR, including when a move is rejected.
Paired 8 vs 4 extension: median EUR 10,633 and 116.64 t savings,
18 cost wins/2 worse; direct CO2 16 better/1 worse; +1.42 ms
median stage, p90 +5.53 ms; actual check count did not increase.
Max audit 4.55e-13. Need independent comparison with unrefreshed
128-check control at same maximum checks, and both refreshed arms.
These are solved plans audited without any MILP training labels.

### Refreshed shutdown menu at matched budget, blind 871652 (Dec 5, 15:04 UTC)

24 newly generated critical grids, 182--211 zones, floor 0.45508.
Same frozen learned plan and instantaneous-cover stage. At max 128
checks, stop64+refresh64 with 8-link fallback beats flat128 on
19 of 24, loses once, ties four; median savings EUR 161,819 and
436.91 t direct CO2 (18 lower, one higher), identical zonal-hourly
ENS and terminal stocks/DR. Paired warm full shutdown block
+18.51 ms median, p90 +37.07 ms. Using the four-link second pass
saved EUR 122,767 and 168.40 t vs flat128 with +17.19 ms stage.
Pairwise 8 vs 4 refreshed: EUR 14,846 and 233.28 t saved with
+2.06 ms stage. All audits <=4.55e-13. This is better generation
of physical candidates, not a learning result; check persistence
through the complete archived chain against the existing guarded
64/96/128 prefix selection, not just flat128.

### Refreshed shutdowns through the full hybrid: 72 archived grid-days (Dec 5, 15:08 UTC)

Native six-family subset (12 per family), same IDs and long references
as the earlier cycle test. Baseline verified against saved old full
cost/ENS/direct CO2; revised pipeline changes only the 128-check early
choice before the same downstream corrections and feasibility audit.
Mathematician: all 12 improve, paired median EUR 662,758 and 3137.82 t
direct CO2 saved, ENS identical; warm paired end-to-audit median −3.54
ms but p90 +62.97 ms, so no claimed speedup. Median gap to long HiGHS
incumbent 37.33% to 34.36%; none of these incumbents proven optimal.
High: EUR 153,438 and 682.55 t median savings; three cost and carbon
regressions, no ENS change; +21.92 ms warm median, p90 +133.28 ms;
median incumbent-relative gap 41.14% to 41.33%.
Across all 72: cost 24 better / 7 worse, direct CO2 23 better / 8
worse, total ENS exactly unchanged, +5.41 ms median warm total time,
p90 +53.92 ms. This gain is from a rule, not new learning. Do not
replace the old policy unconditionally; need broader family quality
assessment and independent selection validation before distillation.

### Full 600-case quality census after shutdown refresh (Dec 5, 15:15 UTC)

Replayed both full audited methods on the identical 600 IDs. No revised
latency claim: this is quality-only; use the separate paired 72 for time.
Mathematician 100: cost lower on 94, higher on four, and paired median
EUR 703,106 saved; direct CO2 lower on 91, higher on seven, median
2992.89 t saved. Median gap to 600 s HiGHS incumbent 30.64% to 29.40%
(6 long references proven). High 100: 79 cheaper, 17 dearer; median
EUR 152,731 and 572.89 t direct CO2 saved; gap 29.21% to 28.23%
(16 proven). No impact in Low or Battery-VRE, mixed in Network operator,
small in Medium. Across 600, 223 cheaper/48 dearer, 207 lower/59 higher
direct CO2, 599 total ENS ties and one lower by 14.99 MWh. Median
incumbent gap 16.71% to 16.53%; no claim of matching MILP. These
are rule gains; assess abstention or keep alternate plans and learn
only from solver-free second-pass candidate traces.

### Refreshed shutdown teacher traces (Dec 5, 15:25 UTC)

Audited solver-free trajectories on disjoint train 871631 and dev
871623, 24 each. Against the frozen rule, the instrumented decoder is
array-identical on all 48. 896 candidate attempts (611 accepted) in
training and 845 (658 accepted) in development; max residual 4.55e-13.
For a contiguous on interval, the fixed affine neuron L+R-1 exactly
reproduces the startup-count change used by the native transition
accounting. On development, deleting the entire run was accepted
101/123, trimming an edge 305/376 and splitting a run 252/346;
although splitting added a startup it still delivered median
EUR 36,287 among successful moves (these are conditioned descriptive
frequencies, not causal rankings). Fit only training rule outcomes.
The first learned test preserves the same candidate menu, exact
checker, and 64-check ceiling, comparing 4-item dynamic lookahead
versus the strongest frozen physical queue and an equally dynamic
no-learning score. Maximum score advantage gate 1.15x plus EUR 3000.

### Distilling the refreshed queue (Dec 5, 15:30 UTC)

From 896 solver-free training traces and 611 positive outcomes, a
15-24-12-1 SiLU head predicts log of realized savings. Same 4-item
dynamic window, 64 check limit and exact decoder. On 24 development
cases, student beats physical refreshed queue on 11 cost cases,
loses three, ties ten; EUR 666,407 cumulative savings but median
zero, p90 +EUR 4513. Adaptive arithmetic queue alone saves EUR
290,625 in aggregate, 9 wins and one loss against base. Against this
adaptive control, student 9 cost wins, five losses, ten ties, EUR
375,782 cumulative savings, median zero and p90 +EUR 24,858. Direct
CO2 vs adaptive: six lower, four higher, zero median and p90 +99.36 t.
Same zone-hourly ENS and horizon terminal conditions. Warm second
stage +2.95 ms median vs adaptive, +9.72 ms vs physical, much of
the dynamic overhead is shared forecast-free physical feature
construction. Max audit 4.55e-13. No promotion or generalized
learning claim from development. Next test independent learned
ranking and analytic fixed-weight folding separately.

### Analytic startup weights in the distilled ranker (Dec 5, 15:36 UTC)

The affine feature DeltaV=L+R-1 can be eliminated from the frozen
ranker's first layer. For its weight vector w and the standard
deviations s, add w*s_L/s_DeltaV and w*s_R/s_DeltaV to the two
standardized input columns; absorb the remaining mean offset and
-1 into the existing bias. No fit or fine-tuning. On all 845
development trace feature rows, maximum log-score error 9.54e-7.
All 24 closed-loop schedules identical, independent audit residual
at most 4.55e-13. Median warm second-stage paired time change
-0.459 ms, p90 +3.77 ms: 15 faster and nine slower. The test
keeps physical feature assembly identical to isolate the score
reparameterization; no reliable acceleration or claimed increase
in learned performance. Preserve frozen scorer before independent
learning evaluation.

### Independent refreshed-queue distillation, seed 871653 (Dec 5, 15:43 UTC)

24 newly generated critical grids 182--212 zones; copied the same
weights by SHA256 before generating the cohort. No fit or threshold
change. Against dynamic arithmetic, four cost wins, six losses, 14
ties; median zero, paired p90 +EUR 14,192, aggregate +EUR 12,862
dearer. Direct CO2 five lower, four higher, zero median and p90
+77.76 t, aggregate -611.46 t. Total and zonal-hourly ENS unchanged;
warm refreshed stage +2.97 ms median, p90 +10.69 ms. Against the
frozen static queue, student improved eight cases, worsened two and
added +9.84 ms in median; the dynamic arithmetic control improved
nine, worsened none and added +5.51 ms. Audit max 4.55e-13 on all.
No consistent advantage from learning over the stronger control.
Keep the physical shift from one queue to two, do not promote the
student. Next seek larger safe changes to how commitments are chosen
(e.g. paired substitution with a better-located already available
unit) rather than a new tuning of this local ranking; preserve the
fossil-floor result as a motivation, not an available learned label.

### Ramp-safe reassignment to already-online thermal units (Dec 5, 15:48 UTC)

After the original up-to-64 four-link shutdown checks, compare the
same fresh eight-link 64-check queue with/without an extra physical
coverage route. For a tentative shutdown, cover wind/spill, storage and
DR first. The last fallback sends existing ramp-safe output from
other committed fossil units through signed residual paths (up to 14
links). Reject any move that raises total fossil MWh or cost, or leaves
unserved power. No new starts at backup units and no reference labels.
On 24 development trees, 13 cost wins, no loss; median savings EUR
1319 and 13.38 t direct CO2, aggregate EUR 844,724. One scenario's
direct CO2 rose against the previous search result despite the
per-move guard; it cannot yet replace the previous rule globally.
Same zonal-hourly ENS and terminal storage/DR; all audits at most
4.55e-13. Added warm second-stage median 0.331 ms, p90 2.16 ms.
Validate this physical option before distilling fresh trajectory labels.

### Independent online thermal fallback, seed 871654 (Dec 5, 16:00 UTC)

24 newly generated critical grids, 181--207 zones. Same frozen plan
and maximum 64 second-pass checks. Reallocations on 11 cases; cost
lower on eight, higher on three, 13 unchanged. Paired median zero,
p90 +EUR 13,291; sum of net change -EUR 171,650. Direct CO2 lower
on nine, higher on two, paired median zero. All zonal-hourly ENS and
terminal levels unchanged. Added warm second-pass time +0.80 ms
median, p90 +11.58 ms. Maximum audit residual 4.55e-13. Do not
replace the established rule; test bounded extension after retaining
the existing accepted plan, with equal-budget no-fallback control.

### Online thermal backup after retaining the full refreshed plan (Dec 5, 16:10 UTC)

In development on 24 grids, preserve the full common 64+64 plan
and compare a further 16 checks, with vs without online backup.
The backed-up branch had nine joint gains, no cost, direct CO2 or
zonal-hourly ENS regressions, and 15 ties. Paired median gains were
zero; aggregate additional savings EUR 656,343 and 3017 t direct
CO2, with median stage difference +0.087 ms, p90 +0.774 ms. Using
backup versus stopping gave 13 joint gains, median EUR 3429 and
28.89 t saved, but this includes the effect of 16 extra attempts.
The equally extended control already saved EUR 2.64m cumulatively
versus stopping. All audit residuals <=4.55e-13. Freeze the equal
16-check comparison on fresh seed 871655 before distillation.

### Independent preserved-plan extension and mechanism, seed 871655 (Dec 5, 16:16 UTC)

24 newly generated critical grids (180--211 zones). With the same
16-check extension budget, backup outperforms the ordinary extension
on seven and ties on 17, with no cost, direct CO2, ENS or terminal
regression. Both paired medians zero, aggregate EUR 262,137 and
986.66 t direct CO2 savings. Warm incremental stage change +0.145 ms
median and +0.806 ms p90; audit residual at most 5.97e-13.

The seven changed plans deterministically reproduce their archived
evaluation totals, and native daily energy balances reconcile at
5.68e-14 MWh max. Compared to the ordinary extension, the backup plan
removes 1516.90 MWh thermal at shut-off units and adds 146.55 MWh at
other units, net 1370.35 MWh saved. It produces 947.34 MWh more
wind and 440.56 MWh more solar, of which 17.54 MWh is offset by
additional net battery charging. Imports, exports, hydro, nuclear,
overgeneration, pumped net charge and total served demand unchanged.
The identity is an energy attribution, not an attribution of EUR;
two additional startups remain. Support from operating units enables
an otherwise infeasible shutdown, allowing more renewable production,
rather than merely relocating fossil generation. Candidate traces
for a distilled filter must still be generated exclusively with this
solver-free rule and an equal-check deterministic control.

### Distilling the rare online-backup decisions (Dec 5, 16:40 UTC)

Online greedy trace retained 515 eligible candidate states, 40
positive for feasible economic backup across eight of 24 training
trees. The 24 separate development grids had 497 rows, 51 positive.
Rows may revisit a candidate at different states; partition by grid,
never individual rows. At the same 16-verification limit, the
student versus the fixed physical order had one win, one loss, and
22 ties; costs EUR 38,010 higher cumulatively and direct CO2 +120 t.
Median changes zero. Same hourly ENS and terminal states. Warm
third stage +0.263 ms median (p90 +3.66 ms). Against the equally
adaptive arithmetic control it had four cost wins and two losses,
but the arithmetic control itself was worse than the fixed order
on this set. Audit max 4.55e-13. Retain the physical order. Test
bounded sparse support and exact programmed min primitives separately.

### Window-scoped backup and programmed minima (Dec 5, 16:50 UTC)

On the 24 development grids (871623), scoping the backup scan to the
shutdown zone and window, with or without programmed ReLU minima,
reproduced every saved plan array exactly (max audit 4.55e-13).
Against the original, paired warm third-pass differences were
+0.009 ms (p90 +0.154) for scoping and +0.029 ms (p90 +0.303)
for scoping plus programming. No acceleration retained. Next:
test a residual tree-cut screen that includes ramp-bounded spare
capacity at *other* online units, comparing equal exact trial budgets
from the same preserved plan; the screen alone does not ensure
multi-hour feasibility.

### Combined cut-screened shutdown menu (Dec 5, 17:00 UTC)

From identical preserved 128 direct + 64/64 refreshed + 16 backup
plans, compare two additional continuations with the same maximum of
16 exact checks. The new queue screens all contiguous intervals
against snapshot residual tree deliverability of spare renewable /
disposed energy and ramp-limited headroom at other online units.
It still executes the same sequential exact trial and guard; snapshot
calculations neither certify feasible ramps nor allow the stopped unit
to supply its own replacement. On the 24 development grids (871623),
paired medians were EUR -19,702 and -188.93 t direct CO2, p90 EUR +2,611
and zero direct CO2, with hourly ENS and terminal states fixed. Cost
18 wins / 3 losses; CO2 19 wins / 2 losses (remaining ties); aggregate
EUR -383,631 and -5,210 t. It made 81 more actual trials cumulatively
despite the common ceiling; do not identify a ranking effect alone.
Warm continuation latency -1.256 ms median / +0.298 ms p90, not
end-to-audit; max audit 4.55e-13. Freeze both branches on new seed
871656. If validated, separate menu coverage from ranking, build
solver-free traces, then test distillation and programmed primitives.

#### Frozen combined-menu validation (Dec 5, 17:10 UTC)

Unseen seed 871656, 24 generated native trees, 180--208 zones.
Compared with the ordinary continuation at the same cap, paired
median EUR -15,002 and -178.65 t direct CO2; cost 17 wins, 1 loss,
6 ties; direct CO2 18 wins and no loss. Both p90 quality differences
zero; hourly ENS and terminal storage and DR states identical.
Totals EUR -631,765 and -5,748 t direct CO2. Warm continuation
-1.725 ms median and +1.813 ms p90 (not total inference), 61 more
actual trials. Against stopping at the shared plan, new branch
made 18 joint improvements and no regressions. Independent
max audit 4.55e-13. Retain the screened menu as a comparator;
separate effects of wider eligibility and learned ranking.
Teacher traces contain gains from the same feasible, solver-free
transaction on training/development seeds 871631/871623, never
this frozen validation lot. No HiGHS comparisons in this test.

#### Common-menu learned ranking (Dec 5, 17:35 UTC)

Teacher gain labels generated by exact solver-free transactions, two
snapshots per training grid, 903 rows (601 positive) on 24 training
trees, 856 rows (778 positive) on separate 24-tree development split.
Training used only the training trace. For testing, top 64 physically
screened candidates form the common menu from a frozen plan; each
arm tests exactly min(8, menu size) alternatives from that same plan
and keeps the best. This is a fixed-state ranking experiment, not the
full sequential greedy continuation. Learned order vs economic
physical order: zero cheaper, two dearer, 22 ties, EUR +8,143 and
+272 t direct CO2 aggregate; one CO2 win and one loss; identical
ENS and terminal state. Shortfall-penalized physical control also
lost to the economic ordering (EUR +12,909 total, 0 wins / 3 losses).
Distilled stage +1.02 ms median (p90 +2.56), full warm load to audit
+53 ms paired median (p90 +384) on single rotated repeats with high
variance; no speedup established. Audit max 4.55e-13. Retain the
stronger physical ranking. Verify numerical equivalence of fixed
ReLU shortfall/readout separately, and do not infer a learning gain.

#### Programmed shortfall inputs (Dec 5, 17:38 UTC)

A fixed affine/ReLU layer computes hourly missing power
max(0, p - delivered) and a fixed subtraction recovers covered power.
Compile these with the interval reductions, but leave the trained
MLP unchanged and retain host-side ordering and feasibility checks.
On all 24 development trees features and plan arrays match bit for
bit. Audit max 4.55e-13. Median paired warm gate latency -0.154 ms
(18 faster, 6 slower, p90 +0.294 ms). This is an exact
reimplementation with a small local timing benefit, not a result
about learned quality. Next physical lever: check whether a bounded
adjacent-hour reduction in the same unit can enable formerly
unavailable shutdown windows without violating ramp, minimum output
or hourly balance. Keep the immutable initial output fixed.

#### Adjacent-hour ramp shaping before shutdown (Dec 5, 17:44 UTC)

On the strongest shared plan (including the screened continuation
already validated), compare one extra ordinary screened continuation
to reserving up to four of the same sixteen exact checks for newly
admissible shutoffs. Check the preceding and/or restarting hour at a
lower thermal output capped by the shutdown/startup ramp, preserve
initial state and all other unit constraints, and cover the
incremental need with spare deliverable renewable or disposed
surplus. Commit the boundary changes atomically with the shutdown.
On 24 development trees, 15/16 newly enabled probes succeeded
across six grids. Paired cost and direct-CO2 medians unchanged,
each with 5 wins / 2 losses; total EUR -385,921 / -1,777 t direct.
Hourly ENS and terminal states unchanged; audit max 4.55e-13.
Stage +2.08 ms median / +15.43 ms p90, no faster case.
Eight more actual checks under the same 16 ceiling. Not a
dominant policy: reserving probes can omit a useful existing
move. Retest after preserving the ordinary continuation, spending
only its unused verification budget (cap sixteen in total).

#### Spend only otherwise unused shutdown checks (Dec 5, 17:47 UTC)

Run the full ordinary branch first, recompute its residual menu,
then spend up to four of the otherwise unused sixteen checks
on atomically shaped boundaries and shutdowns. All 14 such checks
succeeded on five of 24 development trees, with no regressions
vs the ordinary branch. Aggregate EUR -585,795 and -2,506 t direct
CO2, paired medians zero, exact same hourly ENS and terminal
storage/DR. Stage +1.66 ms median (+14.08 ms p90), audit max
4.55e-13. Uses 14 additional actual checks under the same cap,
not evidence that candidate selection at matched actual counts
improved. Freeze both branches on unseen 871657 before learning.

#### Frozen ramp-edge spare-budget validation (Dec 5, 17:50 UTC)

On 24 new trees (181--212 zones; seed 871657), all 22 new
checks accepted on seven grids, and unchanged on the other 17.
Aggregate EUR -722,355 and -3,275 t direct CO2; paired medians
and p90 zero for cost/CO2. Same zone-hour ENS and terminal
storage and DR, max audit 5.12e-13. Additional stage +2.10 ms
median / +15.00 ms p90, measured against the ordinary full
continuation. No claim of overall latency or median-compute-matched
quality gain. Begin same-candidate learning test on training/dev
871631/871623 (no trace from frozen 871657). Since the old
budget is sometimes exhausted, compare exactly the same number
limited to the residual budget and report the number of grids
on which the candidate set is larger than the checking budget.

#### Common-menu rank test on ramp-shaped candidates (Dec 5, 17:55 UTC)

129 solver-free candidate evaluations on training grids, 113 positive.
On 24 disjoint development grids, all three arms started from the
same post-continuation plan and compared the best single move among
the same number of actual probes (17 total/arm, max four/grid).
Only four grids had more options than budget. Both the distilled
and worst-hour-penalized orders tied the ordinary physical rank on
every grid on all three quality metrics, audit max 4.55e-13.
Distilled warm stage median +0.002 ms (p90 +0.67); most grids did
not need a choice. Retain the physical order, and test separately
whether fixed ramp-gap primitives and native enumeration can
eliminate the added screen time for the identical plan.

#### Fixed ramp gaps and compiled enumeration (Dec 5, 17:59 UTC)

Represent both boundary gaps with fixed affine weights [1,-1],
bias zero and ReLU, then use an equivalent compiled candidate
enumeration. The common path capacities, stable sort, learned
weights if present, exact checks and audits are unchanged.
All candidate lists and all plan arrays were exactly preserved
on 24 development trees. Physical continuation stage was faster
on 24/24, median -1.584 ms and p90 -0.031 ms; keeping the distilled
ranking, median -1.648 ms and p90 zero (19/24 faster). This
comparison changes the primitive implementation and vector of
candidate calculations together; cannot credit the speedup to
the weights alone. No claim of better economic or service quality
or equivalent full end-to-end speedup. Fixed compiled screen
replayed on the independently generated cohort 871657.

#### Independent fixed-screen timing (Dec 5, 18:02 UTC)

On the 24 previously frozen 871657 scenarios, identical candidate
lists and exact plan arrays for physical and distilled ranking.
Warm physical stage improved on 24/24, median -1.575 ms and
p90 -0.886 ms; with the distilled order, 22/24 faster, median
-1.710 ms and p90 -0.456 ms. Maximum audit residual 5.12e-13.
This validates the stage timing, not quality of the learned order
relative to the physical control. Start full-chain replay on the
existing balanced 72-scenario archive subset: reproduce the strongest
recorded refreshed control before adding the backup, combined cut,
and compiled ramp screen as a stack. Audit output after downstream
corrections; local incremental gains are not additive by assumption.

#### Whole-chain stack of shutdown corrections (Dec 5, 18:03 UTC)

Balanced archive sample of 72 (12 per six native families). Replayed
exactly the previous refreshed8 control and compared a stack of
already-on backup, combined cut, and ramp-edge continuation using
the compiled screen before the common downstream corrections and
audit. Extra bounded checks, no equal-total-check advantage claim.
Cost down on 34 and up on 2, direct CO2 down on 36 and never up,
total ENS unchanged on all 72. Aggregate EUR -5.015m and -33.863kt
direct CO2, median cost zero. High paired med EUR -25,194/-238t,
gap to long HiGHS incumbent 41.33 to 40.97 percent. Mathematician
paired med EUR -247,567/-1,541t, costs lower 12/12, gap 34.36
to 33.87 percent (no proven optimum in those 12). Pooled gap
17.29 to 17.17 percent, 44/72 references certified. Warm end-to-audit
paired median +1.33 ms/p90 +27.91; Math +27.88 ms median/p90 +128.46.
Times use counterbalanced trials, dropping the first result for
each arm and case, so noisy. A quality-only replay of all 600 using
archived refreshed8 controls is underway. No target reached.

#### 600-grid whole-chain quality replay (Dec 5, 18:06 UTC)

All 600 new plans audited, compared with already saved refreshed8
outputs (reproduced in the 72-grid timing experiment). 256 costs
lower, 24 higher, 320 ties; 275 direct CO2 lower and five higher.
Total ENS unchanged on all 600. Total EUR -36.351m and -248.610kt
direct CO2, both pooled paired medians zero. Pooled median gap vs
HiGHS 600s feasible incumbent 16.53 to 16.43 percent (383 of 600
certified optimal). High: paired med EUR -20,716/-313t, gap 28.23
to 28.19 percent. Mathematician: paired med EUR -149,531/-1066t,
85 cost wins and 4 regressions, gap 29.40 to 29.16 percent. Cases
where the stack gets worse require stagewise diagnostics; do not
promote unconditional use. No new timing in this larger replay,
no evidence of the 5-percent target in extreme families.

#### Stage of first regression in the whole-chain stack (Dec 5, 18:07 UTC)

Replayed both final audited plans on every archive case with a
cost or direct-emissions regression. Of 24 final cost increases,
9 were already above the refreshed control at shutdown-tail
selection, 2 first shifted at the tree correction, 1 at policy,
8 at the carbon/energy repair choice, and 4 at the final battery
cycle adjustment. Of 5 end-to-end direct emissions regressions,
4 first appeared at shutdown-tail selection and 1 at policy.
Maximum final differences EUR +3.379m and +18,818 t direct CO2.
The incumbent comparison remained offline. New check: after both
ordinary/stacked shutdown-tail options are computed, keep the old
branch when the stack is already worse there on any key score;
continue the same downstream chain. Test on the same archive
as a diagnostic, then validate any gain on distinct grids.
An early guard cannot by itself rule out later-stage regressions.

#### Guard against the actual refreshed branch (Dec 5, 18:09 UTC)

The same 600-grid replay after requiring the stacked option to
beat the refreshed control (rather than only the earlier first
queue) at the common intermediate checkpoint: accepted on 270.
Final cost regressions 24 to 15; direct CO2 regressions 5 to 1.
255 lower costs, 269 lower direct CO2, unchanged total ENS on
all 600. EUR -44.654m and -290.404kt direct CO2 cumulatively vs
refreshed8, both pooled paired medians zero. Median HiGHS
600s incumbent gaps still 16.43 percent pooled, 28.07 percent
High and 29.16 percent Mathematician. Same files, not independent
validation of the gate; no timing claimed. Later corrections can
still overturn earlier gains. Next quantify whether keeping a
full audited fallback can eliminate the remaining reversals
without erasing the time advantage, then investigate a larger
dispatch rather than ordering lever.

#### Width of mandatory ramp shaping (Dec 5, 18:11 UTC)

For a fixed proposed shutdown and no upward change relative to
the saved target unit trajectory, cap production by that trajectory
and the on mask, then propagate the allowed increases forward and
allowed decreases backward. This gives the pointwise largest
admissible target trajectory under the cap, provided it still
respects minimum output and the immutable initial ramp. Among 777
pre-screened windows on 24 development trees, 164 required a
reduction beyond the immediate boundary hours. Of these, 91
had enough spare clean or disposed power deliverable at each
off-window hour, but they belonged to only two grids (89 on one).
Both grids had some remaining verification budget. The maximum
number of additional nonadjacent hours was two; median mandatory
off-window replacement among the 91 candidates was 34.40 MWh.
No overlap with the compiled immediately-adjacent menu. This is
a screen, not proof that the storage/DR/lines and full trajectory
can all be reconciled in the combined move. Next verify actual
delivery and audited dispatch via an atomic transaction.

#### Audited multi-hour ramp move (Dec 5, 18:14 UTC)

Extend the adjacent-hour option by one proposal slot, at the same
actual verified counts on all 24 development trees. Reconstruct the
maximum allowable thermal profile for the candidate mask, deliver
each missing off-window MWh with the exact residual paths, then run
the common intra-window transaction. One long move was tried and
accepted, but displaced adjacent-only moves; final paired result
was EUR +5,784 and +43.14 t direct CO2 on that grid, 23 ties.
ENS and terminal stocks were identical. Audit max 4.55e-13.
Stage +0.058 ms median / +0.178 p90. Do not retain, distill or
program an otherwise unsupported quality change. Characterizing
the omitted windows was useful, but it does not establish a
skill gain from learning or from shifting shutdowns longer.

#### Audited final fallback timing (Dec 5, 18:16 UTC)

Share the baseline input, learned forward and refreshed queues.
When the stacked branch passes the intermediate check, carry both
branches through the downstream corrections and independent audit.
Take the stack only if it does not raise audited cost or direct CO2
or increase unserved power in any zone-hour. On the existing
72-grid balanced archive subset, 34 cheaper/lower-emissions and 38
ties, aggregate EUR -5.021m/-33.740 kt direct CO2, median quality
changes zero, no regressions by construction. Warm end-to-audit
paired time +6.36 ms median / +52.83 ms p90; +49.62 ms median
in the Mathematician family. The 72-run gap measurements remain
unchanged vs the earlier whole-stack replay (17.29 to 17.17
percent pooled). Compute more than the refreshed control, but
only replay both tails when an alternative passes the first
check. Independent 871658 runtime replay underway.

#### Independent timing of the final fallback (Dec 5, 18:19 UTC)

Twenty-four new critical trees, 182--212 zones, seed 871658
(768 generation attempts due to only 21 eligible in the
preflight 384; unchanged selection rule and threshold).
Seven reduction pairs, 17 ties, EUR -396,243/-2,333 t direct
CO2 total, medians zero, unchanged ENS. Paired warm
end-to-audit +10.27 ms median / +80.17 ms p90, balanced repeats
after warm-up. No new HiGHS timings or reference gap on this
generated cohort. Test whether auditing only the chosen plan
with a verified fallback retains quality and reduces overhead.

#### Audit only the selected final plan (Dec 5, 18:20 UTC)

Keep the same final candidates and physical comparison. Independently
audit only the selected plan, with an audited original fallback if
the selected plan fails. On the 24 critical holdout replay all cost,
unserved-energy and direct-CO2 scores identical to double-audit.
Paired warm end-to-audit latency -2.859 ms median and +1.866 ms p90
vs double audit; 15/24 faster. This is not a speedup versus the
old refreshed policy, or a gain from learning. Recompute the cost
and fossil-floor accounting on the full 200 difficult archive
cases against separately stored HiGHS incumbents; use none of
those reference decisions in policy selection or training.

#### Remaining cost and fossil floor on the latest guarded stack (Dec 5, 18:23 UTC)

200 archived High/Mathematician cases, regenerated and independently
validated after final branch selection, matched to saved HiGHS
600s incumbents only after dispatch. Among the 98 in each family
with negligible ENS in both plans, paired median remaining gaps
are EUR 7.00m/11.87m, including median lost export credits
EUR 4.30m/7.19m, thermal fuel +1.06m/+2.18m and battery-cycle
cost +0.79m/+0.89m. Do not add independent medians. Among 82/86
cases with positive fossil-volume gap, fixed commitment and thermal
ramps lock at least 56.6/73.9 percent of that gap at the paired
median even before requiring nodal balance; not a share of the
economic gap. Positive unavoidable fuel quantity gaps 62/82
and 82/86 respectively. Some incumbents unaudited as optimal;
16/6 of all 100/100 are certified. Assess where the export
difference comes from and how sensitive it is to credit levels.

#### Export mechanism after the final guard (Dec 5, 18:25 UTC)

On the matched negligible-ENS 98 High and 98 Mathematician cases,
the export anchor's unsaturated inbound component contains a median
one zone. On hours of larger net exports in the incumbent, median
increment 3,098/5,707 MWh; contribution from fossil generation in
the anchor's reachable component 2,547/5,589 MWh, incremental
inbound across the saturated borders zero at the median. Exact
nodal accounting verified, independent component medians not
additive. Signed additional export medians 2,877/5,675 MWh.
Reprice only exports at 100 EUR/MWh at fixed plans, leave other
terms untouched: paired median gaps EUR 3.06m/5.05m (vs 7.00m/11.87m).
This is a fixed-plan accounting sensitivity, not a result of
reoptimization or evidence that the benchmark's capped input
price is a forward price. Try reinvesting at most 25 or 50 percent
of separately verified downstream fossil savings into ramp-safe
exports, as an explicit cost-carbon frontier, not a candidate
that must beat the best low-carbon branch on all scores.

#### Export trade-off using realized fossil savings (Dec 5, 18:27 UTC)

On the 24 critical seed 871658 used as development for this
experiment, reinvesting at most one-quarter of final fossil-volume
savings at the export anchor saved EUR 410,071 cumulatively on
two plans while giving back 196 t direct CO2 relative to the
unspent variant. At half, EUR 1.090m saved across three and
469 t given back, 21 ties; medians zero, ENS unchanged. Both
variants remained no worse in cost, direct CO2 and ENS than
the prior refreshed control by audit. They do not dominate the
strongest frozen low-carbon variant and are not promoted.
Next test whether the original 5% cost target is attainable
under the guarded hybrid's observed direct-CO2 and total-ENS caps:
solve the native formulation offline on 24 preselected archive
cases, compare certified lower bounds and validated incumbents
against 105% of the archived unconstrained HiGHS solution.
No plans from this diagnostic can enter training or inference.

#### Archived witnesses already satisfy the same caps (Dec 5, 18:34 UTC)

The cost--carbon tension at the export anchor is real locally but
does not explain most whole-plan cost gaps. Checking validated
long HiGHS dispatches against the final hybrid's direct CO2
and total ENS (tolerances 1e-4) gives an explicit cost target
witness on 84/100 High and 87/100 Mathematician cases:
82/98 and 86/98 among pairs with negligible unserved energy.
On the targeted balanced subset, 11/12 High and 10/12 Math
already have such a witness. Direct factor 0.72 t/MWh consistent
with benchmark. Thus aggregate cost target cannot be dismissed
as physically incompatible with the hybrid's current footprint.
No optimizer is used in the policy to find these witnesses,
and no assertion for the remaining cases. Cold 20s capped HiGHS
on the balanced subset returned just one incumbent and no
bound that rules out the target; archived feasible witnesses
supersede the cold nonfinding. Run initialized checks only
on the three unresolved balanced examples.

#### Initialized capped reference on three unresolved examples (Dec 5, 18:36 UTC)

The other 21 in the selected balanced 24 already have archived
witnesses. On the three without one, regenerated and independently
validated the guarded plan as a MIP start (APPSI HiGHS, 60s,
one thread per case). Three new incumbents validated against
native constraints and caps; none within 5% of its corresponding
archived unconstrained reference. Best feasible comparisons
for the three gaps had median 13.07%; the High case reached
6.05%. The certified lower gap median -0.014%; no lower bound
excludes 5%. Entirely offline diagnostic, and unresolved only
for those three under these comparisons. In parallel in the
research sequence, start a new solver-free physical resource
combination instead of another ranking test: allow one
battery-to-battery relay when a transfer path is unavailable
both at sourcing and use but open at an intermediate hour.
Cap both stores' modes, power, energy and terminal stocks.

#### Relay through two batteries (Dec 5, 18:38 UTC)

After the full guarded schedule, try one atomic donor-battery
charge from local curtailed/spilled electricity, transfer at an
intermediate open path, then sink-battery discharge to replace
thermal generation at the sink. Only consider paths congested
at the original charge hour and final discharge hour, so a
single local battery cannot deliver the same transaction across
this path. Both device modes, power, energy/retention, terminal
states, line flows and thermal ramps checked. On 24 development
trees only one relay delivered anything: 18.21 MWh replacing
thermal, EUR -6,186 and -13.11 t direct CO2, same ENS; all 24
independently audited. Added stage 7.72 ms median / 8.69 p90.
The narrow transaction is not useful to retain; it does not
test unrestricted two-store or earlier joint commitments.
Next focus larger scheduling changes: a paired off-window
and root-export commitment proposed upstream and verified under
same whole-plan carbon/service caps, rather than a post-hoc
fossil increment or another local rerank.
#### Early export-side thermal shift with an exact final comparator (Dec 5, 18:43 UTC)

The first two-tail pilot (stacked_early_anchor_dev_871623) compared the candidate against the refreshed arm for acceptance, rather than against the strongest chosen final plan. Its five cost wins and four carbon regressions are exploratory, not a result of a strict guard. The corrected replay (stacked_early_anchor_guard_dev_871623) first retains the actual guarded winner in both arms. Only if the upstream shift makes a positive export-side thermal change does the challenger run a third downstream pass and audit. It accepts a strict cost saving with no higher direct CO2 or zonal-hourly ENS than that actual winner. Upstream thermal spending is capped at half of measured earlier thermal savings; no label or solver is used for scheduling.

Same 24 development trees, three alternating runs per arm and warm median of runs two and three: a third pass was run on five cases. One accepted (EUR -301,625.09; -127.41 t direct CO2); 23 ties; no ENS change; all plans audited. Warm end-to-audit paired delta +4.25 ms median / +80.77 ms p90, positive on 15/24. Not promoted or distilled: too little frequent benefit, added latency, and no new held-out result. Next isolate profitable time-shifting using zero-carbon exports versus non-root thermal displacement; compare against the exact winner, not only upstream commits.
#### Non-market thermal displacement, archived paired balance (Dec 5, 18:54 UTC)

forensic_native_nonroot_thermal.py, results/native_nonroot_thermal_forensics_v1. Reconstruct the frozen audited final winner on the 200 High/Mathematician cases, verify its objective against the earlier paired forensic output, use long HiGHS only for post-hoc comparison. Restrict summary to 82 High and 86 Mathematician where both have negligible ENS and HiGHS has no higher systemwide ENS or direct thermal CO2. Define selected cells per case as all nonmarket zone-hours in which the guarded hybrid produces more fossil power. For these cells only, sum the change in each signed balance term, check the exact identity, and separately examine minimum-output/ramp envelopes and concentration. This is not a counterfactual feasible dispatch or retrofit of HiGHS decisions.

The median positive-cell fossil difference is 28.00 and 47.78 GWh, respectively. Within-case shares, then medians: reference unit off in 97.4 and 99.7 percent; 89.0 and 95.5 percent of the difference lies below the hybrid's fixed-commitment ramp floor; 54.5 and 58.9 percent concentrated in the top tenth of zones by selected-cell difference. Median signed incremental interzone inflow in selected cells is 23.69 and 43.44 GWh, much larger than median local hydro (1.97 and 0.18 GWh) and net battery (1.58 and 2.40 GWh). Component medians need not sum to the positive fossil difference; inflow is not source attribution. The signed nonmarket difference is only 13.38 and 18.11 GWh after offsetting hours with higher reference fossil output. Next trace the additional transfers beyond the receiving zone to distinguish fuel relocalisation from nonthermal availability, then test earlier commitments coupled across subtrees without using MILP decisions as inputs.
#### Origin of increments replacing nonmarket fossil generation (Dec 5, 18:57 UTC)

forensic_native_nonroot_trace.py; native_nonroot_trace_forensics_v2. For each hour form a directed tree of signed line-flow differences, with positive and negative changes of individual nodal balance terms as supply and withdrawal. Assign sources proportionally among local withdrawals and outgoing flows; track share ending at each selected thermal decrease. This is a conservative accounting convention, not unique physical or causal attribution. Checked each nodal differential identity, acyclic completion, closure of replacement totals, full plan audit, and reference/expected alignment. Same matched 82 High and 86 Mathematician: family median within-case shares of selected positive differences from increased non-market thermal elsewhere 29.4 and 41.4 percent; net battery/pumped 29.8 and 30.0 percent; reservoir hydro 26.5 and 11.4 percent. The median root-fossil share is zero in both, even though root fossil contributes to the separate export difference. Remote storage shares alone are 22.2 and 21.4 percent, mostly not local. Separate component shares are paired medians and must not be added as an exact partition on a typical case. These results nominate simultaneous early displacement of commitment across connected zones, coordinated with reachable battery/hydro, not simply pushing the export anchor harder. Build and score such candidates using only native inputs and the frozen learned schedule.
#### Coordinated standby donor and storage after commitment screening (Dec 5, 19:03 UTC)

benchmark_native_joint_donor_storage.py, development native_storage_thermal_v1/joint_donor_storage_dev_871623. Starting from the strongest guarded learned hybrid in all arms, construct identical 16-slot lists for the two challengers, retaining windows with some reachable clean energy and a nearby potentially eligible standby unit. Start with firm direct coverage; try charging/discharging across time and zones, recoverable DR, and already-on thermal; one arm may also start one standby donor interval after those options. Its minimum, ramp envelope, remaining shortage, line path and startup cost are checked jointly. Preserve end inventories and restore service exactly before acceptance. Finish and audit against the actual incumbent, not the pre-tail comparison. Three arm orders rotated across runs; report median of repeats two and three.

On 24 development trees, both challenger arms checked the same 349 proposals and returned exactly the same four quality outcomes; optional standby generation was proposed on 52 trials but never selected. The physical screen with existing storage and generation coverage saved cost and direct CO2 on 20/24 cases, median EUR 23,321.82 and 257.55 t direct CO2, same ENS. Its warm end-to-audit overhead was 50.32 ms median and 97.12 ms p90. Do not retain or distil the standby start. Freeze both arms on new seed 871659 as a negative control and a validation of the screen; then distil rankings for the physical screen only if the quality advantage replicates.
Frozen validation (seed 871659, 24 independent 181--210 zone trees): the screened rule lowered both cost and direct CO2 on 22/24, with paired medians EUR -25,921.59 and -292.54 t; unchanged ENS in every case and all plans audited. Warm end-to-audit overhead +17.47 ms median / +94.16 ms p90. Equal 352 proposals in both rule arms; standby start provisionally touched 53 trials but never selected, all paired quality results identical to screened rule alone. Use the screened rule as the teacher; retain strongest exact predecessor and full audited final comparisons.
Distillation follow-up (19:09 UTC): benchmark_native_joint_donor_distill.py. Train on 949 exact solver-free trial gains (453 positive) from 24 development trees 871623; no labels from reference solutions. Log cost gain before downstream completion is the target, with exact transaction/audit retained for all ranks. Replay 871659 separately, no fit on that cohort, same candidate set and eight actual validations, physical16 as a stronger control. Learned rank vs physical8: 8 cost wins, 9 losses, 7 ties, median cost zero, median +8.62 t direct CO2, 12 CO2 losses, same ENS, warm +4.32 ms median and +94.62 ms p90. Vs physical16: 5/9/10, cost median zero, aggregate +2,285 t, latency median -0.82 ms/p90 +67.53 ms. Fixed ReLU weights implemented min(thermal,reachable clean) as x-ReLU(x-y), directly assigned, with identical selected candidates and all quality on 24; warm -1.30 ms median/+80.14 ms p90 versus learned input min, not a reproducible speed claim. Do not retain learned rank. Next try moving the physical step into an existing guarded branch to pay for only the new checks, or train on whole final paired cost and carbon if a material ceiling exists.
#### Compute/quality trade-off of fusing the new queue (Dec 5, 19:12 UTC)

benchmark_native_joint_queue_fusion.py, joint_queue_fusion_dev_871623. Compare the strongest current audited plan, its strict extra-tail rule, and a two-finished-tail fusion that modifies the stacked branch before completion and keeps just the old refreshed branch as fallback. The latter does not get to see the unmodified stacked outcome; it is not a guard against the current strongest plan. On 24 development trees, the extra-tail rule reproduced the prior paired gains exactly. Fusion versus that strict rule made three costs higher (EUR 36,515 total; median zero), with identical hourly ENS and a median warm saving of 13.83 ms (+58.38 ms at p90). Against the strongest base it won 19 cases on cost and lost one (EUR +11,772); median still +22.75 ms warm. No promotion. Compile the exact strict rule menu rather than dropping the needed comparison.
Exact compiled screening (benchmark_native_joint_queue_compile.py, joint_queue_compile_dev_871623). Compile availability checks and interval sums; compare ordinary min against ReLU programmed with fixed hidden rows (1,0) and (1,-1) and output (1,-1). All three versions produced identical 16-slot lists and byte-identical complete plans on all 24 development trees. Menu preparation accelerated on all 24 (paired median -3.72 ms, p90 -1.01 ms) for ordinary compiled min; fixed ReLU versus compiled min differs by only 0.0004 ms median. No evidence of end-to-audit acceleration from the menu change alone (+7.87 ms median in this noisy replay), nor any advantage attributable to programmed weights. Next test deferred independent audit of only the returned branch, with audit-failure fallbacks, using a fresh cohort.
#### Deferred final audit on a third independent batch (Dec 5, 19:17 UTC)

benchmark_native_joint_queue_audit.py, native_storage_thermal_v1/joint_queue_audit_blind_871660. For both the no-extra-queue and compiled 16-slot strict variants, compare auditing every completed branch with using physical arrays to pick the plan before independent audit of that selected plan. Retain the incumbent as audit fallback; when necessary fall back to the original branch audit. The numerical dominance gate is the same; it still compares against the true incumbent.

On 24 fresh 180--212-zone grid scenarios the audited plans were byte-identical in both paired audit variants. Deferring audits for the screened variant saved 29.55 ms paired warm median, p90 +3.23 ms (21/24 faster), and avoided 24 redundant audits. Independent audit still ran exactly once/plan, no fallback needed on this batch. The strict comparison is against the equally deferred incumbent (“strong1”): 16/24 quality gains, median cost EUR -20,941.66 and direct CO2 -164.33 t, every ENS unchanged; extra computation +9.99 ms warm median/+30.60 ms p90. Thus deleting repeated audits helps but does not make the more substantive search cost-free. No new conclusions against a MILP optimum. Profile where the 16 checks spend time before applying a cumulative storage bound; do not reject plausible contracts using an individual battery bound if another donor or recovery mode could cover the residual.
#### Batching physically checked off-windows within the same queue (Dec 5, 19:23 UTC)

benchmark_native_joint_queue_batch.py, joint_queue_batch_dev_871623. Compare the deferred-audit incumbent, best of 16 independent trials, and replaying the same ordered 16 against the current revised plan and retaining each successful change. Sequential updates spend line headroom and storage once and update renewable/DR/thermal actions; final service and carbon are protected against the actual incumbent, not against the independently selected challenger. Both challengers run one complete final replay and one independent output audit. On 24 development trees, single gave 20 accepted windows total and batch 63; the batch improved cost on 15/24 versus single, was worse on two, paired median EUR -22,828; direct CO2 -411 t median, 16 wins/one loss, ENS unchanged. Warm paired +1.34 ms median / +58.62 ms p90. Against the no-extra-queue incumbent batch cost wins 19/24, median EUR -46,734 and -746 t, +21.41 ms median. Freeze both variants on seed 871661 and do not claim guarded dominance over the single choice.
Independent 871661 (182--214 zones, 24 trees) confirmed batching. Same menus, at most 16 calls, 21 single changes versus 62 batched ones, zero observed difference in ENS. Versus single: 16 cost wins, four losses, four ties, median EUR -9,270; direct CO2 -255 t median (18 wins/two losses); median warm difference +0.18 ms, p90 +58.12 ms. Versus no-extra-queue incumbent: EUR -57,546 and -507 t median, 19 joint gains, +15.00 ms median. The batch is not certified to improve the stronger single policy on every case.
Development extension (benchmark_native_joint_queue_salvage.py, joint_queue_salvage_dev_871623). A later candidate for a now-off unit is an immediate known no-op; traverse up to 64 ranked windows and reserve the original 16 substantive trial slots for candidates still fully on. On the same 24 development trees, skipped 85 such windows; 19 more realized actions in total, eight further joint cost and CO2 gains versus batching, 16 ties, identical ENS, medians zero. Total EUR -2.387m and -9,618 t direct, heavily concentrated in one case; warm +2.01 ms median / +66.46 ms p90. Not yet validated independently; batch/single archive replay in progress to measure actual distance to the longer HiGHS reference.
Archived evaluation-only cost comparison (forensic_native_joint_queue_archive.py, native_joint_queue_forensics_200_v1). On 100 High and 100 Mathematician cases, independently audited all selected final plans and paired against the previously saved HiGHS 600-second incumbents (22 proven optima). Batch median gap is 27.97% High and 29.16% Mathematician, versus 28.07% and 29.16% for guarded incumbent; only one per family within 5% of the archived reference for all arms. The batch lowered cost and direct CO2 on 56 High and 74 Mathematician cases, with paired median EUR -8,518 / -73,605 and -254 / -856 t respectively, no ENS change; conservative tight guard choosing from both single and batch did not change median gaps. These sample medians of costs and ratios need not move by the same amount. This establishes that passing more coordinated shutdowns improves the hybrid without plausibly closing the main objective gap. Archive timings were intentionally not measured.
Independent salvage validation (871662, 24 new 179--210-zone grids): 73 certainly invalid overlapping windows skipped, nine extra realized shutdowns, six further joint wins versus batch, 18 ties and no worse ENS. Cost and carbon medians both zero; EUR -140,508 and -1,561 t direct over the sample. End-to-audit paired median -0.17 ms and p90 +61.30 ms; no robust claim of acceleration. This conservative budget recycling is a smaller gain than suggested by the development aggregate. Move focus to initial, not only corrective, allumages.
#### Day-ahead clean-coverage signal upstream of thermal scheduling (Dec 5, 19:34 UTC)

benchmark_native_forecast_clean_commit.py, initial_clean_forecast_dev_871623_v3. Run a tree-limited allocation of forecast solar/wind/run-of-river and minimum nuclear generation, optionally including locally simulated battery trajectories with the normal terminal envelope. Use predicted residual only as a proposal to turn off or derate thermal in the initial learned schedule; evaluate the complete same storage-aware hybrid for each policy, with no HiGHS labels. Broad advisory changes on 24 development trees cut direct CO2 (-2,442 t median without an advisory battery; -3,909 t with it) but increased ENS (+133 or +367 MWh median) and cost (+EUR 1.64m or +EUR 3.95m). These are audited but unsafe to choose compared with the incumbent, not a pure efficiency gain. The clean-only variant proposed a median 867 zone-hour shutoffs and 1,052 deratings, showing why turning an optimistic forecast into an indiscriminate schedule is a poor contract. Do not retain or distil. Test a bounded number of per-unit ramp-aware multihour proposals instead.
Bounded one-unit finite-state planning (benchmark_native_forecast_commit_dp.py, initial_clean_forecast_dp_dev_871623). A discretized per-unit advisory DP enforces its own initial/ramp/commitment transitions, makes no LP/MILP calls, proposes only decreases and changes at most twelve nonmarket units upstream. Comparing local clean plus battery signal to its tree-routed version on the same 24 development trees: both zero median ENS change but four and six service regressions respectively; local median EUR +1,233 and -641 t direct, tree +EUR 37,837 and -207 t. Cost wins 12 and 11. The downstream exact physical plan is audited, but these independently run proposals are not strict policy improvements and are not retained. The next comparison feeds back only the shutdown windows already verified under the existing complete physical rule, as an internal no-label feasibility-constrained ceiling.
Feedback ceiling (benchmark_native_feedback_commit.py, initial_feedback_commit_dev_871623). Extract only windows accepted by the best batched physical plan on the same scenario, inject those shutoff signals upstream and recompute the full tail. Do not copy any reference solution. On 24 development trees, 19 have an eligible feedback proposal. Echo-only raw proposals cost more on all 19, and none pass the full service/carbon/cost guard; all original final plans retained. Allowing another 16 checks on the echo path gave just three joint wins/21 ties, EUR -338,189 and -2,305 t direct in total, medians zero, unchanged ENS, and +287 ms warm median. This is a more expensive search, not an improvement at equal budget. Shutdown bits alone do not carry the matching dispatch changes, even when they came from feasible same-scenario plans.
#### Can the native decoder represent a verified hybrid trajectory? (Dec 5, 19:42 UTC)

forensic_native_decoder_roundtrip.py, decoder_roundtrip_dev_871623. Take 24 independently audited self-generated hybrid plans; analytically invert the seven asset controls using the realized state/context. No fitting and no external reference labels. Replay with original greedy exchange, or with a diagnostic signed edge-and-market request from the corresponding audited plan, still capacity capped and nodal balance re-evaluated. Round-trip a directly decoded plan as an inversion sanity control.

All 24 old decodes reproduced thermal commitment, thermal energy, storage and DR to numerical precision and passed audit, but no objective was recovered; median EUR +7.85m, almost unchanged total ENS/direct CO2, local ENS changed in nine cases, flow absolute sum error 159.8 GWh across lines, and hydro/nuclear output changed because their request offsets depend on incoming exchange. Guided saved-flow replay recovered all 24 services, direct emissions and flows at numerical precision, and costs within EUR 2.20 on every plan (21 within 0.001), with solar/wind splits differing even at the same combined renewable power. This is a measurement of representation and of the existing decoder's greedy choices, not a held-out forecast, a 7.85m operating gain, or evidence that edges are independent outputs: on a tree they can also be recovered from complete balanced nodal injections. Separate hydro feedback from spill/flow effects next.
Controls on the same 24 audited plans (forensic_native_nodal_roundtrip.py, nodal_roundtrip_dev_871623; forensic_native_joint_decoder_physics.py, joint_decoder_physics_dev_871623). Freeze exact equipment powers including hydro and nuclear: default greedy transport and curtailment still cost EUR +8.57m median. By retaining only the intended solar/wind outputs as well as dispatchable assets, greedy tree netting recovered cost on all 24, though location of unserved energy shifted on nine. Computing line and market flows from complete nodal injections (including overgeneration disposal and ENS) reconstructed all 24 plans numerically, ~60 microseconds median for the arithmetic alone. Explaining that edge output is not mathematically needed on a tree. The existing programmed spill recut applied to exact device commands and default renewable handling also recovered 23/24 costs and nearly zero overgeneration error, but retained the nine cases with a shifted ENS location. Recut after context-dependent hydro/nuclear commands leaves EUR -32,043 median versus the original audited plan, still not an exact replay; absolute stationary set points and the chosen accounting of spill matter. No predicted quantities were tested in these controls. Test evaluating earlier same-budget learned candidate choice after tree recut, instead of using a greedy cost that can include artificial spill penalties.
Forecast-only application to the existing early ranker (benchmark_native_recut_early_rank.py, recut_early_rank_dev_871623). Exactly 36 of the same kinds of raw learned proposals per arm; use arithmetic graph surplus recut before ranking the entire candidate in early verification. Returning the original chosen output lets all later corrections run unchanged. On the 24 development trees, shifted final plans on 19; cost median unchanged (10 lower, 9 higher), service improved on three by a total 48.53 MWh; direct emissions median -14.67 t, six increases; paired warm +4.43 ms median. Adding same fixed tree service recovery before scoring produced the exact same plans. Not accepted as an unguarded replacement. Labels for early learned proposals are still trained on old costs, so fit strictly matching raw versus recut-adjusted arithmetic targets on this development group and replay specifically to isolate whether better pricing helps learning.
Matched corrected-label distillation (benchmark_native_recut_label_distill.py, recut_label_distill_replay_871662). Fit two identical MLPs on the same 2,298 candidates (positive sets 1,173 and 1,182) from 24 dev scenarios, with only the solver-free target differing: greedy cost vs cost after fixed tree recut, both strict service during label construction. Replay on a disjoint, previously frozen 24-case set with identical 36 verifications and same post-recut evaluator for the fresh models and physics comparator. Corrected-label versus greedy-label median zero for all three quality metrics, 8/5/11 cost wins/losses/ties, one ENS increase. Against physical sorting, median EUR -258 is not material, direct CO2 +64 t median and 15 increases, ENS worse twice, warm -7.89 ms median/+33.18 ms p90. Against original frozen learned rank and unmodified predecoder, median cost zero and direct emissions +92 t. Fixed ReLU recut is isolated in the reconstruction controls, not evidence that the new fit improves quality. No new learned policy promoted.
#### Absolute device commands within the early candidate budget (Dec 5, 19:54 UTC)

benchmark_native_absolute_decoupled.py, absolute_unmixed_dev_871623_v2. Relative control and absolute challenger both value the same 36 types/budget of frozen learned candidates after the programmed spill recut. Under the absolute intervention, an unrelated proposal no longer automatically changes nuclear or hydro setpoints through the incoming flow; direct device edits still can. Project each through identical physical capacity/ramp/stock constraints and shared full hybrid. Before each of three proposal rounds, assert the absolute no-change conversion reproduces the incumbent; no fallbacks were triggered in the reported 24-tree run. Re-express a chosen action in contextual coordinates before shared downstream stages.

Relative to recut-adjusted scoring with original coupled device commands, the absolute challenger was worse by median EUR 16,261, won 10/24 on cost, and increased ENS three times and direct CO2 on 14. Warm median +23.01 ms. Relative to the original unadjusted score it has mildly lower median cost but one substantial service regression, so not retained. The clean representation diagnostic is not evidence that holding both setpoints fixed is a better search policy. Next propose an actual coupled bidirectional time-and-space reallocation rather than just changing the semantics of the same candidate menu.
#### Use nuclear headroom to release the same reservoir water at a better hour (Dec 5, 19:56 UTC)

benchmark_native_nuclear_hydro_relay.py, nuclear_hydro_relay_dev_871623. After the strongest audited batched schedule and usual hydro retiming using excess generated electricity, try a conditional three-resource transfer. At one hour, nuclear with available capacity/ramp replaces hydro on a feasible path. At a different hour, use that same water to displace thermal on a feasible path. Check signed limits at both times, hydro inventory across the interval and exactly unchanged terminal reservoir stocks, startup schedule and zonal-hourly ENS. Same strong incumbent, all plans audited.

On 24 development trees, usual retiming generates 14 gains, but the additional nuclear/hydro relay matters only in three, with 197.49 MWh rescheduled and EUR 28,776 / 142.19 t direct saved in total; medians zero and +21.62 ms warm median versus retiming (p90 +65.07 ms). No promotion/distillation. Rather than iterate minor changes, directly measure an offline ceiling under overall and hourly service constraints and the frozen thermal commitment.
#### Restricted optimal dispatch ceiling with frozen commitment (Dec 5, 20:05 UTC)

forensic_native_frozen_commitment_writer.py, native_frozen_commitment_writer_24_v1. Evaluation only, fixed cohort of 12 High and 12 Mathematician cases. The incumbent is the audited no-solver hybrid with the strongest salvaged shutdown queue. Pin its binary values and solve over continuous actions, imposing no increase in unserved energy at any zone-hour and no increase in total direct CO2. Also keep thermal commitment/startups fixed and relax every other binary to [0,1] to get a more optimistic lower bound with frozen thermal decisions. Independent audits of all 24 fixed-all schedules; all 48 LP statuses optimal. Cross-checked the native-format writer and APPSI paths on four cases; objectives coincide numerically. These solves are never used as labels, samples, candidate actions, inference, or training.

Pooled paired median saving with all binaries fixed EUR 1.678m, about 25.37% of the paired gap (sample median of fractions). The median percentage gap to archived 600-second HiGHS goes from 35.31% to 25.78%; it is still 25.53% under the optimistic relaxation keeping only the thermal decisions. Only 1/24 within 5% in both experiments (reference 2/24 proven optimal). Family figures: High 40.62->25.83% fixed all ->25.64% optimistic; Mathematician 33.52->23.84% ->23.63%; EUR 1.597m and EUR 2.331m typical fixed-all continuous gains respectively. These are bounds conditional on the current commitments and caps, not proof no solver-free architecture could hit 5%. The substantial continuous margin does not on its own remove the need to change thermal commitments for the stated target on this group. Next test whole-window coupled commitment offers from forecasts, with no imported solver decisions.
Initial action-menu check (benchmark_native_early_pair_actions.py, early_pair_actions_dev_871623). Replace up to half of each 12-candidate round with opt-in two-zone, all-day joint nuclear-to-thermal ramps, at the same actual 36 checks and unchanged score after recut. Keeping the unchanged late hybrid, the new pair was selected in only one of 72 rounds. Against same recut control, 8 wins/8 losses/8 ties on cost, medians zero, three total-service regressions, +EUR 284.7k over the lot. This menu moves continuous power under existing thermal minima rather than solving the missing commitment lever, and is not retained. Next test an atomic three-unit move: consolidate two shutdowns together onto one spare donor, only if residual flows share the true capacity.
Shared standby donor with two simultaneous recipients (benchmark_native_shared_donor_triplet.py, shared_donor_triplet_dev_871623). Freeze the best preexisting trajectory; screen two recipient 3/6/12-hour stop windows and a common standby donor within four links. Replay both direct clean replacements, then require exactly the joint uncovered demand through the donor's minimum, ramp, startup/shutdown envelope and common signed path budget. Control allows clean replacement only with exactly the same 281 evaluated offers. On 24 development trees no joint candidate improved any final plan; both outputs were exact ties, added +12.75 ms warm median vs strongest. Losing behavior can come from real feasibility, high minimum load, path congestion or the narrow menu; the null does not rule out simultaneous rescheduling more broadly. Not retained. At the next stage, report feasibility rejection categories or move to learning explicit coordinated stock/commitment trajectories instead of enlarging this unchanged menu.

#### Geographic restriction of the thermal-commitment ceiling (Dec 5, 20:13 UTC)

forensic_native_commitment_geography.py, native_commitment_geography_24_v1. Same 24 frozen scenarios and guarded baseline as in the previous evaluation-only diagnostic. Compare an optimistic LP permitting fractional thermal commitments/startups only at the external market zone or at most two edges away, only farther away, and everywhere. All relax nonthermal modes; hourly zonal ENS and total direct CO2 remain capped by the audited hybrid. Modal relaxations are cost lower bounds, never actionable schedules or training labels. All 96 solves are optimal; the all-thermal-fixed control agrees with the previous solver within EUR 0.000003 on all 24.

Median of six eligible thermal zones near the market, 126.5 farther away. Holding all thermal choices fixed leaves 25.53% median gap; near-only leaves 17.45% (three cases within 5%), far-only 16.44% (five within 5%). In High, neither geographic relaxation reaches 5% on any case. Fully relaxing commitments gives a bound within 5% on all 24, median -0.24% relative to the archived 600 s incumbents (two proven); this is not a feasible binary schedule. Relative to the shared fixed-thermal bound, median reductions are EUR 1.616m near-only, 1.823m far-only, and 5.904m combined. The paired excess reduction over the sum of the two separate reductions is EUR 1.598m median, positive in 16/24, measuring non-additivity of this relaxation, not the realized saving of a controller. The lever is not confined to the market node. Follow with a no-label whole-day unit trajectory correction with exact replacement over remaining line headroom, comparing allowed discrete changes against the same candidate menu and budget with fixed on/off states. This one-unit control is deliberately narrower than the system-wide change implied by the lower bound.

Whole-day finite-state physical correction pilot (20:17 UTC), benchmark_native_whole_day_clean_commitment.py, whole_day_clean_commitment_dev_871623. Start from the salvaged hybrid with an alternative end-to-end ranker checkpoint. Match the top 16 candidate units selected by deliverable spare supply, actual weighted feasible tree routing of unused electricity, and sequential stock/flow accounting. Replan each eligible thermal unit jointly over the full horizon, either staying at identical commitment or allowing it to shut down, with the same explicit output states, initial conditions, ramp limits and startup/shutdown constraints. The only other edit is delivery of verified spare supply to replace the decreased fossil output. No labels or LP/MILP at inference. On 24 development trees, binary-enabled vs continuous-only median cost -EUR 15,227 and direct CO2 -58.3 t, 13 wins / 11 ties, 736 fossil-unit-hours switched off, same zone-hour ENS, same storage and DR, and the same 292 evaluated unit opportunities. Median warm latency delta +0.23 ms versus continuous-only (p90 +62.9 ms); versus own unmodified baseline -EUR 16,365, -59.6 t, 15 wins/9 ties, +8.47 ms median/+72.16 ms p90. The trial is a pilot with a different frozen ranker, not a result against the current strongest checkpoint. Baseline identity verified for the local/dev checkpoint against four archived cases while end-to-end/train did not match in three of those four. Exact matched baseline rerun is in progress under whole_day_clean_commitment_matched_dev_871623.

Matched strongest checkpoint on the same development scenarios (20:19 UTC), whole_day_clean_commitment_matched_dev_871623. The underlying ranker is native_anticipation_local_v1/dev/checkpoint.pt (hash in protocol). On 24 cases, discrete-aware correction lowered cost and direct CO2 on 15/24 versus the frozen salvaged hybrid, tied on nine, and left each zone-hour ENS, storage and DR unchanged. Median EUR -13,405 and -52.2 t direct; aggregate EUR -6.43m and -27,679 t, concentrated in a subset. Warm end-to-verified-plan -19.64 ms median but +46.28 ms p90, no robust speedup. At the same 292 evaluations as the fixed-commitment control, changing the mask saves EUR 9,350 and 38.88 t direct in median, 13 wins / 11 ties; 623 total units x hours switched off, warm +1.16 ms median / +40.38 ms p90. The rule is physical, not a learned improvement. Freeze on independently generated extreme trees (871663) before distillation.

Independent native replication (Dec 5, 20:22 UTC), whole_day_clean_commitment_blind_871663. Freeze the same strongest local-ranker checkpoint, threshold, and 16-unit ceiling on 24 newly generated 181--209-zone extreme grids. Relative to the identical continuous-only candidate menu (303 probes per arm), making commitment editable gains EUR 21,188 and 58.32 t direct CO2 in paired median, wins jointly on 17/24, ties seven; 495 unit-hours switched off. Per-cell ENS, storage, and DR unchanged in every plan. One route trial rejected in each correction arm. Paired end-to-audited-plan latency -39.51 ms median / +60.94 ms p90 against fixed commitment. Against the unmodified hybrid, median gains EUR 24,756 / 80.69 t direct, 18 wins and six ties, +7.68 ms warm median / +62.95 ms p90. The isolated arithmetic stage was not separately timed here; no claim of speedup or of closeness to HiGHS on this generated sample. Next separate distillation of teacher masks from the analytic reconstruction and test programmed ReLU as its own arm.

Whole-day mask distillation and fixed ramp cell (Dec 5, 20:25 UTC), benchmark_native_whole_day_shutdown_distill.py, whole_day_shutdown_distill_blind_871664. Train 292 solver-free unit traces and 623 positive off-hour decisions, selecting loss on a disjoint scenario subset of development; freeze on 24 newly generated 179--209-zone cases, with equal unit budgets. The student proposes binary patterns at three thresholds (and no-change fallback); control tests deterministic lengths of independently fully replaceable runs, with the same ceiling. Both use a two-sweep analytic ramp reconstruction and identical signed delivery/audit, with no teacher search at inference. The teacher's dynamic program is a different kind of single full trajectory check, not an equal mask-check budget. Student costs EUR 10,317 more and emits 38.88 t more direct CO2 in paired median than the simple physical pattern (4 lower, 14 higher, 6 equal on cost); versus teacher it is EUR 34,048 and 174.96 t worse (18 losses, six ties). Hourly zonal ENS invariant. Warm median -1.15 ms vs physical / -6.18 ms vs teacher, p90 +49.83/+52.55 ms. Programming the exact max(a,b)=a+ReLU(b-a) ramp primitive preserves the student's plans byte-for-byte across all 24, with +4.44 ms median/+76.29 ms p90 and no quality gain. Verified both versions against enumerating 600 small integer masks (190 feasible, no mismatch). The routing and candidate conditions are not compiled into the cell. Keep the teacher as the stronger practical rule; do not retain the learned variant.

Archive transfer, Dec 5 20:27 UTC, forensic_native_whole_day_commitment_archive.py, native_whole_day_commitment_archive_200_v1. Replay identical frozen strongest hybrid and whole-day rule on 100 High and 100 Mathematician cases, comparing afterward to archived HiGHS 600-second incumbents (16/6 proven). Improvement in cost and direct CO2 on 83 and 88 cases respectively, no regressions, zonal-hourly ENS unchanged, paired medians EUR -33,216 / -70,502 and -181 / -350 t. The median relative cost gap only moves 27.97% -> 27.82% High, 29.16% -> 29.06% Mathematician. p90 157.95% -> 155.71% and 87.43% -> 86.81%; still one within 5% per family, only the one High case supported by a certified optimum. No measured latency on this archive run. The signed trade schedules are unchanged by this rule. Keep the physical improvement, but the strict 5% criterion remains unmet.

Whole-day fossil/battery coordination, Dec 5 20:28 UTC, benchmark_native_whole_day_battery_coupled.py, whole_day_battery_coupled_dev_871623. After the strongest verified whole-day grid rule, run an equal menu of 274 same-zone fossil-plus-battery opportunities across the 24 development trees. Preserve original signed network flows, exact terminal battery stock and zonal-hourly service, unchanged pumped storage/DR. Finite states cover fossil entire-day power/on-off and 11 exact or discretized battery inventory choices, using local spare generation and accounting for storage efficiency/degradation cost. Relative to the identical fuel trajectory search with battery stock fixed, 4 more joint cost/CO2 wins and 20 ties; medians zero, aggregate EUR -122,793 and -583.2 t direct, 12 additional off unit-hours, nine revised battery traces. Median paired -0.72 ms, p90 +65.69 ms. No typical gain, do not promote or distill. Separately, a new exact segment algorithm for the verified same-stock whole-day rule passed 500 small weighted brute-force schedules, including both arithmetic and fixed ReLU ramp envelopes; native performance check pending.

Exact thermal segment method, Dec 5 20:30 UTC, native_thermal_segment_schedule.py and benchmark_native_whole_day_segments.py, whole_day_segments_dev_871623. Given the same supply cap at each hour, the two ramp cones give the pointwise minimum thermal path for every contiguous on block. Make those blocks arcs with startup costs and compatible off hours between them. Compute the cheapest path through the horizon with no discretized MW states. It solves the one-unit surrogate exactly under this envelope, not the full network. Arithmetic and max(a,b)=a+ReLU(b-a) reported zero mismatches against 500 small weighted brute-force schedules. On 24 native development cases, both methods and the earlier 13-state grid had identical cost, direct CO2, hourly service and eliminated on-hours at the same probe budget. Arithmetic exact vs grid warm end-to-audit +2.06 ms median/+62.56 ms p90, programmed vs arithmetic exact -1.09 ms median/+59.48 ms p90. No quality gain or robust acceleration.

Native upstream delivery certificates, Dec 5 20:33 UTC (forensic_native_commitment_tree_screen.py and forensic_native_commitment_energy_screen.py). Replay the initial masks from earlier aggressive clean-only and storage-aware forecasts on 24 development trees. Protect independently audited incumbent ENS at each zone-hour; optimistic capacity checks allow any other flexible quantities. Hourly tree upper-envelope screen (thermal startup/shutdown ramp bounds, possible battery/pumped discharge, optimistic remaining DR recovery) rejects 6/17 clean-only and 8/20 storage-aware cases with increased final aggregate ENS, all safely impossible under those fixed initial masks. The 24 known feasible schedules all pass. Plain nameplate upper screen rejects four and seven, respectively. A tighter accumulated interval test bounds fossil, hydro water, storage energy and repayable DR across every contiguous interval and transmission cut. It safely rejects 9/17 and 11/20 final ENS regressions, three additional in each arm. Nine storage-aware regressions still pass the cumulative test, as do eight clean-only regressions. Screen arithmetic median 0.081 ms hourly and 0.353--0.355 ms cumulative, excluding initial mask construction and independent audit. This only rules out frozen initial on/off choices under an optimistic relaxation; it does not prove a final plan is infeasible if later stages change the mask. Next obtain an evaluation-only dispatch ceiling to isolate feasibility of the remaining masks from capability of the actual decoder.

Evaluation-only fixed forecast mask feasibility, Dec 5 20:35 UTC (forensic_native_forecast_mask_ceiling.py, forecast_mask_ceiling_dev_871623). Repeat the 24-case diagnostic allowing any relaxed continuous control and fractional nonthermal modes, fixing every thermal commitment and startup to the original forecast-derived values. Pin each zone-hour ENS to no more than the independently audited standard hybrid, and optionally impose its aggregate direct CO2 cap. All 24 own fixed thermal choices give optimal continuous bounds. With both caps, 22 clean-only masks and 20 storage-aware masks are proven infeasible by their LP relaxation, one optimal each (EUR 7.13m/3.99m more expensive than own relaxed optimum), one time limit each, plus two storage Unknown statuses. Without CO2 cap, nine clean and 12 storage remain infeasible, and 14/11 give a feasible relaxation (one timeout per arm). None of the solved variants beats the own relaxed objective, even without the carbon cap. These results isolate irreducible supply or carbon problems for the frozen initial masks; no learned model used HiGHS labels and no optimal LP vectors saved for training. Do not equate relaxed feasibility or solver timeouts with an executable plan.

Low-cost carbon feasibility certificate, Dec 5 20:37 UTC (forensic_native_commitment_carbon_screen.py). Compute a lower bound on mandatory fossil energy from the candidate's online minimums and ramp-compatible initial output. Add the least extra power needed after optimistic energy delivery across each signed subtree interval; take the tightest disjoint partition of the day to avoid counting the same fossil energy twice. No labels or LP runs inside the arithmetic certificate; verify against fully audited incumbent CO2 on all 24 cases. Alone it rejects 19 clean-only masks and 14 storage-aware masks, median bound above CO2 cap 3760 / 761 t respectively. Combining it with the cumulative supply flag rejects all 22 LP-certified infeasible clean masks plus a timeout, and 18 of 20 LP-certified infeasible storage masks plus one timeout and two indeterminate cases. Neither LP-feasible candidate nor any own known valid schedule flagged. Cumulative supply and carbon arithmetic stage medians ~0.35/0.36 ms independently; not an end-to-end speed result and not sufficient to certify masks that pass.

Supply-only interval repair, Dec 5 20:39 UTC (benchmark_native_commitment_interval_repair.py, commitment_interval_repair_dev_871623). Starting from the strongest frozen network plus 16-unit full-day rule, compare the same second clean forecast branch with and without up to four local thermal restorations in the worst cumulative-cut subtree. Restore 15 groups on nine of 24 development trees and clear all initial optimistic supply violations. Before guarding, total ENS and cost fall by 3.64 GWh and EUR 34.05m against the unsafe forecast, but direct CO2 rises by 4,427 t. These raw improvements are not adopted: the guard selects exactly the same four scenarios as the unmodified forecast, no additional delivered gains; median warm +39.7 ms compared with forecast and +277.5 ms compared with strongest unmodified. Keep the physical diagnostic, not the repair. Next compare ranking matched proposals using both the supply and carbon certificates.

Joint scoring of commitment repairs, Dec 5 20:42 UTC (benchmark_native_commitment_joint_screen.py, commitment_joint_screen_dev_871623). Shared proposal family and cap of twelve early raw decodes; score the cumulative shortage alone, or add the physical carbon lower-bound excess in fossil-energy units. Both use a common full-plan Pareto guard. On 24 development trees, combined scoring lowers its own carbon certificate in 19 cases (median -1,265 t) but leaves a worse supply certificate in seven. Final median quality difference zero; four final cost losses, no wins, and two vs four final candidates accepted. Actual proposal counts were 220 vs 132 due early stopping, not equal realized budget. The joint score sacrifices relevant opportunities rather than solving the coupled decision; do not retain. Testing an unchanged eight-candidate menu with certificates as strict screening instead of a soft penalty.

Screen as an upstream filter, Dec 5 20:44 UTC (benchmark_native_commitment_forecast_menu.py, commitment_forecast_menu_dev_871623). Exactly eight forecast mixtures per scenario (two supply forecasts times four fixed strengths), same direct recut score, and the same strongest final correction/audit. Filter with both physical certificates, or score all eight; either way only one receives full replay. On 24 development trees, five of 192 initial masks pass both certificates, across four scenarios. Hard filtering takes the fallback in 20, and none of its four proposals improves the final plan. Unfiltered menu delivers three guarded gains; strict filtering loses all three (+0.018 s paired median, +0.152 s p90). The certificates are valid for the initial mask they check, but the hybrid downstream can change commitment; therefore they are not valid hard rejection of the full search trajectory. Do not retain. Test an independently structured direct tree merit redispatch after the strongest full-day thermal plan.

Direct hourly tree merit-stack replay (Dec 5 20:47 UTC), benchmark_native_merit_stack_tree.py, merit_stack_tree_dev_871623. After the frozen learned hybrid plus audited full-horizon thermal rule, freeze commitment, storage, DR and hydro. Build jointly safe rectangular thermal and nuclear ramp bands, pool price-ordered finite supply/disposal offers bottom-up on the signed transport tree, clip each branch stack to its line limits, and select zero aggregate imbalance at the root. Both sides of the external market have the same unit price on these scenarios. Test four fixed fuel prices with no increase in fossil generation allowed in any hour. No LP, MILP, or solver label anywhere in this clearing. On 250 small bounded integer trees the scalar implementation matches exhaustive enumeration (100 feasible); native development gives 22 gains and two ties, paired median EUR 8,058 saved, aggregate EUR 211,698, same zonal service, median CO2 unchanged (five reductions, 31.1t aggregate reduction), no gross trade change. Warm end-to-verified plan +86.6 ms median / +131.2 ms p90 with Python stack. Not yet promoted; test mixed hours under exact daily fossil budget and compiled equivalent, with any generalization claim based on a fresh cohort.

Daily carbon reallocation at unchanged hourly offer menus (Dec 5 20:48 UTC), benchmark_native_merit_stack_daily.py, merit_stack_daily_dev_871623. Compare the same native ramp box/four clearing prices with protected fossil generation in each hour, or pick from nondominated hourly costs by marginal upgrade against exact total-day fossil cap. Baseline is always feasible; if the greedy finite allocation does not improve its cost, fall back to baseline. On 24 development trees daily sharing yields no additional wins and loses five vs hourly (aggregate EUR +25,254, +2.14 t direct, medians both zero), stable ENS, +0.0666 s p90 and negligible paired median latency delta. This comparison does not imply the cap itself cannot help, only that these offers and greedy allocation do not. Keep hourly result as candidate. Compiled identical merit stack now in timing replay; full ramp envelope alternating hours prepared as separate follow-up.

Compiled tree clearing, Dec 5 20:50 UTC (native_merit_stack_compiled.py and benchmark_native_merit_stack_compiled.py, merit_stack_compiled_dev_871623). Stable global offer priority follows the same (cost, zone, control) ordering, with a compiled subtree ledger. Verified against scalar clearing on 24 development trees: same cost, hourly zonal service, direct CO2 and imports/exports to numerical precision and same count of modified hours. End-to-audited plan compiled vs scalar -43.39 ms median/+20.29 ms p90; vs unmodified strongest +40.18 ms paired median on this replay. This only changes running time, not learned weights or plans. A fresh exact repeat on seed 871665 has started; compiling the outer per-hour loop is a separate stage.

Independent compiled hourly stack run (Dec 5 20:53 UTC), merit_stack_compiled_blind_871665, 24 newly generated 181--211-zone extreme trees. Scalar and compiled return equal quality to numerical precision on all 24. Compared with the unmodified strongest hybrid, median saving EUR 4,834, 19 material cost wins (>EUR 1) and five numerical ties, no regressions. ENS exactly unchanged, direct CO2 lower on six and unchanged on 18, median zero and EUR 354,473 / 76.2 t cumulative savings. Gross exports unchanged. Warm compiled paired timing +25.63 ms median/+87.62 ms p90 against strongest (scalar +60.00/+146.07). Compiled vs scalar -55.23 ms median/+6.85 ms p90. Results replicate the cost correction outside development; this is arithmetic, not learned. Latency not dominated versus unmodified. Test closer pricing at the hourly direct-emissions boundary to avoid wasting admissible resources.

Hour-specific bracket around the fossil cap (Dec 5 20:55 UTC), benchmark_native_merit_stack_bracket.py, merit_stack_bracket_dev_871623. Native thermal plants share a variable price. Evaluating just below and above the price at which an offer changes position locates the two continuous clearing schedules that bracket the fossil cap. Interpolate their continuous controls and signed trade, keep thermals/storage/DR binary commitments fixed except market sign rebuilt from net transfer; no aggregation of fallback solver plans. On 24 development trees, eight additional cost wins and no losses vs the initial fixed fee list, unchanged ENS/direct emissions, median paired cost gain zero and aggregate EUR 31,792. Warm median -13.22 ms and p90 +39.43 ms, fewer price probes. Full-loop compiled equivalent pending. A global whole-day bracket counterpart is prepared but not run, distinct from previously ineffective greedy daily menu.

Preordered compiled bracket loop (Dec 5 20:58 UTC), benchmark_native_merit_stack_bracket_kernel.py, merit_stack_bracket_kernel_dev_871623. Compare the same native branch interpolation with hourly calls versus one fully compiled loop reusing globally stable ranks. Economics, zonal-hourly service, CO2/trade match to numerical precision on all 24 development trees. One near-tie hour differs at tolerance. Additional compilation brings no robust speedup over the existing compiled inner kernel (+5.84 ms paired median, +87.70 ms p90); relative to unmodified strongest, savings EUR 8,337 median and warm +34.03 ms. Next avoid invoking full clearing for every hour: learn a rank from verified solver-free per-hour gain and compare the same eight-hour allowance against a deterministic comparator.

Paired scenario bootstrap on independent 871665 hourly compiled replay (20,000 scenario resamples, 95% percentile interval for medians): cost delta EUR [-22,167, -1,746], warm latency delta [-20.70, +45.66] ms, direct CO2 median zero to floating precision. Descriptive uncertainty for this set of 24 draws; not a claim of acceleration, latency noninferiority, or performance across other native families.

Rank promising hours, Dec 5 21:03 UTC (benchmark_native_merit_stack_hour_distill.py, merit_stack_hour_distill_blind_871666). Train a compact ranker on 576 physical hourly benchmark targets from 24 development trees (293 positive), held-by-scenario validation; no MILP labels. On 24 independent native grids, compare the same eight exact hour clears using local renewable/nuclear merit score or learned labels, and full 24 as ceiling. Against physical 8, learner saves EUR 74.65 in paired median, wins 12, loses six, ties six, aggregate EUR 29,932 lower, no change in zone-hour ENS. Direct CO2 three better, three worse (median zero), warm +15.67 ms median /+144.67 p90. Learning captures median 49.6% of the full correction among cases with nontrivial savings, versus 42.7% physical, but is EUR 9,805 above fully clearing 24 hours in paired median, losses 23, warm -22.65 ms median and +116.89ms p90. Calendar selection is not a robust replacement for full exact clearing. Next compare against a stronger signed-tree deliverability ranking and its no-learning fixed ReLU primitive on another frozen cohort.

Paired scenario bootstrap on 871666 learned-eight versus physical-eight (20,000 draws): median EUR delta 95% percentile interval [-2,726, 0] to solver-audit precision, median warm time difference [-54.85, +64.07] ms. Do not infer robust speed or a large typical gain from the aggregate monetary savings.

Directional physics comparator and programmed offers, Dec 5 21:07 UTC, benchmark_native_merit_stack_hour_physics.py on new 871667 (24 grids, 179--210 zones). Freeze previous ranker and compare exact same eight-hour allowance against a more informative untrained rule: send available nuclear power and unused electricity through signed remaining capacity toward local thermal cuts, and rank by value. Learner median cost difference 0, eight wins, ten losses and six ties; aggregate EUR 47,056 dearer, higher direct CO2 on six/no reductions, unchanged ENS, warm +30.82 ms median/+130.86 p90. No learned improvement over the stronger control. A fixed ReLU version of the capacity clipping maintained median metrics but its near-tie hour ordering caused five cost losses and one gain, total EUR 16,751 dearer, paired +9.89 ms versus arithmetic. Numerical tie audit pending; do not treat an alternative selected due to precision as a learned or programmed gain.

Directional fixed-cell precision audit, Dec 5 21:08 UTC, forensic_native_merit_hour_ties.py (same 24 archived decisions). Arithmetic and programmed ranking scores differ by at most 2.273e-11; identical exact selection on 18 cases. Quantize both scores to seven decimal EUR and stable hour tie-break; all 24 regain identical eight-hour choices. The raw programmed cost losses were numerical tie effects, not true differences in the ranking rule. No fixed-weight gain.

Paired reservoir release with exact price clearing (Dec 5 21:11 UTC), benchmark_native_merit_stack_hydro_pair.py, merit_stack_hydro_pair_dev_871623. Start from full-horizon thermal hybrid plus carbon-bracket merit correction. Allow up to 16 same-reservoir release shifts ranked by a directional value proxy; keep terminal inventory, local service and direct CO2 no worse, and reclear both affected hours with signed flows and explicit ramp-safe boxes. Across 24 development trees, 11 scenarios save EUR >1, none visibly worse, paired median cost ~0 and total EUR 71,874 saved; CO2 median 0 and 77.3t saved across two cases, same zonal service. Warm +62.93 ms median /+145.77ms p90. Some benchmark transactions redistribute water between cost-equivalent hours and register only numerical improvements; do not infer energy value from their quantity. Do not retain as always-on.

Adjacent-hour block action, Dec 5 21:15 UTC (benchmark_native_ramp_adjacent_pair_budget.py, ramp_adjacent_pair_budget_dev_871623). Synthetic native-compatible counterexample verified: each isolated fossil-to-nuclear shipment is ramp blocked, both together shift 4 MWh from fossil to nuclear. Native pilot checks the same 391,604 candidate hour-block/path combinations on 24 development trees after the full frozen hybrid and strongest merit clearing; the same disjoint eight-hour budget permits singles only or admits pairs charged two slots. None of the candidate routes allows positive replacement, including the pairs; plans and outcomes unchanged. Does not refute temporal complementarity in other sources/settings. Next check the physical reasons for no opportunities at four versus fourteen links and test continuous asymmetric whole-day ramp envelopes, not more copies of identical fixed blocks.

Directional opportunity audit, Dec 5 21:17 UTC (forensic_native_ramp_transfer_room.py, ramp_transfer_room_dev_871623). Stored best plans on 24 development trees before and after the conservative merit correction. Median theoretical nuclear headroom 284,819 MWh after, and roughly 2,765 MWh of simultaneously wall-clock thermal output above minimum ignoring the network. A positive donor/receiver hour exists on 20 scenarios at four links after static bounds, but on zero at signed route headroom even before imposing ramps. Widening to fourteen links gives positive signed headroom on five scenarios (134 candidate donor/receiver-hours), narrowing with exact singleton ramp constraints to one scenario (eight candidate arc-hours). Raw candidate counts are not independently realizable volumes; no throughput conservation double counting. Most opportunity is lost to routing, and the long paths that remain are further constrained by ramps. This motivates using 14 links in the next matched full-day continuous/asymmetric envelope, not rerunning the 4-link block experiment.

Whole-day directional transfer envelope, Dec 5 21:21 UTC (benchmark_native_ramp_transfer_envelope.py, ramp_transfer_envelope_dev_871623). Matched eight-pair ceiling and 14-link radius under independent hourly ramp boxes or a coupled asymmetric day envelope for replacing above-minimum fossil generation with nuclear. Arithmetic and fixed-weight minimum checked on 320 enumerated small cases. One gain on 24 development trees relative to hourly boxes (EUR 2,886, 9.40 t direct CO2, 13.06 MWh added substitution), 23 ties; compared with no pass, the same case saves EUR 13,682 and 44.58 t. ENS unchanged. Warm end-to-verified plan +1.74 ms paired median/+87.30 ms p90 vs no pass, -18.93 ms/+114.91 ms vs box. Programmed weights reproduce decisions but add +30.67 ms median vs scalar. No robust median gain, no distillation or promotion. Next test storage charging to separate the hours of nuclear availability and fossil displacement.

Nuclear-assisted charging bridge, Dec 5 21:24 UTC (benchmark_native_nuclear_charge_bridge.py, nuclear_charge_bridge_dev_871623). Paired development comparison, 24 trees with same 14-link routing, terminal storage exactly preserved, commitments fixed and zonal-hourly ENS unchanged. Compared with clean renewable-only charging, adding nuclear supply generated 590 MWh on eight cases, but final net cost improved on two and increased on six (median 0, EUR +6,771 aggregate); direct CO2 lower on four (110.5 t total), never higher. Warm end-to-verified plan +3.21 ms paired median/+148.16 ms p90. Against no pass renewable-only gains median EUR 632 and 13.3 t, 15 wins, +21 ms median/+153 ms p90. The competing sources affect later choices, so a larger greedy candidate menu is not monotone. Keep nuclear charging as a possible Pareto alternative, not a replacement or a target for distillation yet. The next matched menu tests if actual fossil shutdown (rather than above-minimum displacement) gives enough value to justify coordinated nuclear routing.

Nuclear-supported fossil shutdown, Dec 5 21:27 UTC (benchmark_native_routed_nuclear_commitment_dp.py, routed_nuclear_commitment_dp_dev_871623). A 24-hour finite-state dynamic program compares the same routed nuclear and fossil unit pairs (up to eight, 14 links) allowing above-minimum production displacement only or also permitting the fossil group to switch off. Physical rates, startup/shutdown limits, startup cost, signed line headroom and zonal-hourly service are retained. The continuous-only arm changed no plans. Allowing shutdown saves EUR 4,364 and 19.44 t direct CO2 in paired median, wins 12/24 with no loss and same ENS; EUR 591,430 and 2,527 t total, 48 unit-hours off. Warm end-to-verified plan +6.85 ms median/+62.73 ms p90 versus fixed commitment and +3.32 ms/+67.50 ms p90 versus unmodified. Freeze this variant for 24 independent critical grids, seed 871668; not yet evidence of transfer or a learned contribution.

Nuclear-supported fossil shutdown, independent 871668 (Dec 5 21:30 UTC). Same frozen eight-pair/14-link DP and strongest starting plan on 24 new critical trees. Eight joint cost/direct CO2 wins, sixteen ties, no regressions or zone-hour ENS changes. Relative to fixed commitment, paired medians zero, totals EUR 192,388 and 855.36 t lower (1,188 MWh replaced, 12 fewer operating unit-hours), warm -4.43 ms paired median/+65.49 ms p90. Relative to no pass EUR 192,648 saved and 856.59 t lower, medians zero; -1.94 ms median/+63.73 ms p90. Not evidence of faster service. This physical rule has a positive minority effect, weaker than on development. Collect candidate-level rule traces on development only, then compare learned versus physics ranking at the same candidate limit with a shared decoder.

Distilled ranking for nuclear-supported shutdown, Dec 5 21:34 UTC (benchmark_native_routed_nuclear_distill.py; fresh routings 871669, 24 trees with 180--210 zones). Fit a 32/16 SiLU ranking head to 2,109 unlabelled-by-MILP, single-pair physical trace rewards (364 positive) from 24 development trees. Only candidate ordering is distilled; the same trajectory DP still decodes all arms, so this is not yet a standalone neural replacement for the rule. Same eight checks per case (fewer where the menu is smaller), original physical ordering versus a no-learning score emphasizing whole shutdown room, versus learned ordering. Against original physics: 7 cost wins/4 losses/13 ties, median zero, EUR 105,134 and 562.69 t direct CO2 worse in aggregate; same hourly ENS; warm +4.06 ms median/+70.87 ms p90. Against the shutdown room score: 5 wins/5 losses, EUR 42,382 and 561.19 t worse in aggregate, same ENS; warm +3.53 ms/+68.32 ms p90. Do not retain ranker. Investigate strong negative cases and exact weight-programmed physical pre-screen, before proposing direct schedule imitation without the teaching DP.

Direct shutdown trajectory distillation and fixed-weight capacity gate, Dec 5 21:39 UTC (benchmark_native_routed_nuclear_trajectory_student.py, routed_nuclear_trajectory_student_blind_871670). On 1,064 physical pair traces from 24 development trees (374 off-hour labels), train a 24-output binary mask predictor. Test 24 unseen 180--211-zone critical trees and the same eight-pair ceiling. Student transfers the old output in all predicted off-hours; fixed-commitment output in other hours is unchanged. No teaching dynamic programming at either student inference: complete invalid proposals are rejected rather than reshaped. The programmed min cell explicitly uses two fixed ReLU neurons for nuclear and signed line headroom and masks the learned output before the common exact checker. Physical teacher saves EUR 381,343 and 2,061 t direct CO2 over baseline on eight cases. Both students improve just two (EUR 8,490 and 117 t total, zero medians), giving back EUR 372,853 and 1,944 t direct CO2 compared with teacher; ENS unchanged. Programmed gating cuts proposed pairs 16 to 5 but final plans unchanged; warm +4.83 ms paired median/+68.17 ms p90 vs student. Do not retain. Next measure the best physically feasible full-off intervals without any active-hour ramp adjustments, to separate model error from restricted action space.

Action-space diagnosis for direct outage imitation, Dec 5 21:43 UTC (benchmark_native_routed_nuclear_state_ablation.py, routed_nuclear_state_ablation_diag_871670). Revisit the already exposed 24 trajectory-student test instances for diagnosis only. Force unchanged production on every hour that remains online (two states: keep or stop), add one feasible partial endpoint, add both endpoint and midpoint, or use the full 13 states. Same candidate order and eight-pair ceiling. All four variants give identical cost, zone-hour ENS, direct CO2, accepted pairs and off-hours to numerical precision: EUR 381,343 / 2,061 t direct CO2 saved on eight grids, 50 unit-hours off. No observed latency advantage for reducing state count (two-state about +1.36 ms paired median vs full). Thus the weak direct network in this cohort did not need access to partial online-power actions to reproduce the rule; the shortfall is in choosing a feasible valuable time sequence in this decoder. Freeze arithmetic and programmed two-state recurrences for a fresh cohort to test genuine transfer.

Fixed-weight two-state recurrence, Dec 5 21:46 UTC (benchmark_native_routed_nuclear_fixed_recurrence.py, routed_nuclear_fixed_recurrence_blind_871671). Encode the compare operation in the min-plus recurrence as a fixed ReLU cell, with feasibility masks and path reconstruction staying outside the cell. 24 independent 183--208-zone trees, same up to eight pairs. Programmed and arithmetic two-state versions agree on cost, service, CO2, substitution and off-hours for all cases; both improve ten grids compared with the starting hybrid (EUR 753,435 and 3,820 t direct CO2 saved in total, medians zero, service exactly unchanged). Compared with the old 13-state rule, two-state wins one case and loses one (EUR 4,072 and 38.37 t lower in aggregate), same service, -3.08 ms paired median/+59.86 ms p90 warm. The two-state action restriction is not identically equivalent to full on new systems; sequential pair interactions can make it better as well as worse. Programmed versus arithmetic +1.34 ms median/+73.28 ms p90, no speedup. Follow with combined clean donor coverage at fixed fossil transition envelope.

Multiple nuclear donors for one fossil outage, Dec 5 21:48 UTC (benchmark_native_routed_joint_nuclear.py, routed_joint_nuclear_dev_871623). Compare conservative ramp boxes with the same order of up to eight distinct fossil groups and one versus up to four nuclear sources per group. Additional sources change no audited plans on 24 development trees despite 315 extra pair checks. Single-source diverse selection beats the earlier eight-pair queue on 10/24 with no loss and unchanged zonal-hourly ENS; EUR 298,040 and 1,477 t direct CO2 saved in aggregate, paired medians zero, median +/− a few warm milliseconds, ~60 ms positive p90. It uses 148 pair checks versus 162 in the older queue, and changes both diversity and transition representation, so do not ascribe the gain to redundancy removal alone yet. Next use the exact same DP with full and diversified queues, holding the realized pair budget fixed via filling.

Diverse shutdown queue at identical realized budget, Dec 5 21:51 UTC (benchmark_native_routed_nuclear_diversify.py, routed_nuclear_diversify_dev_871623). Freeze same 13-state DP, original rough candidate scores, routes up to 14 links and starting hybrid. Compare raw top eight nuclear/fossil pairs with first considering one pair per distinct fossil group, then filling spare positions with the original repeat possibilities. Both perform exactly 162 pair checks across 24 development trees, matched case by case. Diverse queue cost and direct CO2 lower on 10/24 with no regressions: aggregate EUR 298,040 and 1,477 t saved, paired medians zero, ENS exact throughout; warm -4.62 ms paired median/+65.57 ms p90, no established acceleration. Not filling spare places performed 148 checks and produced the same outcomes; this was not the strict equal-budget contrast. Freeze both variants on seed 871672.

Diverse shutdown queue, independent 871672 (Dec 5 21:54 UTC). Frozen rule on 24 further native critical networks with 183--212 zones. Raw and diverse-filled order use exactly 183 checks total, equal per case. Seven joint cost and direct CO2 wins; 17 ties, no losses and no zonal-hourly ENS changes. Aggregate EUR 142,460 and 856 t direct CO2 saved, paired median zero; end-to-verified plan +2.59 ms paired median/+61.89 ms p90. No-fill also reproduced all results and used 13 fewer pair checks, without robust speed difference. Against no final nuclear shutdown pass rather than against the earlier pair queue, median benefits were EUR 16,654 and 77.76 t, with 16 wins. These results validate an ordering rule, not learning or a 5 percent gap result. Next test an existing frozen learned donor ranker within the same first-visit order for groups and same budget, against two physical donor selectors.

Learn donor within a frozen distinct-target priority, Dec 5 21:57 UTC (benchmark_native_routed_nuclear_donor_student.py, blind 871673). Reuse frozen trace-trained 32/16 ranker (2,109, 364 positive). Hold target ordering, up to 8 actual checks and full trajectory decoder fixed. Compare picking donor by original physical score, a whole-outage physical score, or the learned local gain. On 24 further critical trees with 181--210 zones, both physical selectors reach the same metrics. Learned selector saves EUR 22,645 on one, ties 23, no loss; direct CO2 and zonal-hourly ENS unchanged, paired medians zero, +4.14ms warm median/+66.86ms p90 versus original physical ordering. No general learned contribution established, no promotion. Next replay physically diversified rule and exact merit correction on the same archived 200 extreme cases for the realistic HiGHS gap, with no reference cost passed to inference.

Realistic gap after exact clearing and diverse nuclear shutdown, Dec 5 22:02 UTC (forensic_native_routed_nuclear_archive.py, native_routed_nuclear_archive_200_v1). Regenerate 100 High and 100 Mathematician cases from the fixed archive, without giving reference costs to inference. Compare the existing 16-unit full-day starting hybrid, then exact hour-by-hour carbon-bracket clearing, then the frozen eight-pair diverse shutoff pass. Median cost gaps to archived HiGHS@600s feasible incumbents move 27.82 -> 27.79 -> 27.09 percent High and 29.06 -> 28.85 -> 28.66 percent Mathematician; p90 155.71 -> 149.81 and 86.81 -> 83.67. Both additions together lower cost on 99 High and 100 Mathematician, paired median EUR 57,815/201,519 lower; direct CO2 lower on 80/87, medians 311/642 t lower; zonal-hourly ENS unchanged, no quality regressions. Just one case in each family within 5 percent of its incumbent; only the High case is certified at 5 percent, with 22 proven references overall. No latency measured on this diagnostic archive. Large remaining gap despite robust physical gains. Further refine adaptive candidate ordering only as secondary; main target needs intervention earlier in initial planning.

Adaptive diversified queue, Dec 5 22:04 UTC (benchmark_native_routed_nuclear_adaptive.py, routed_nuclear_adaptive_dev_871623). Preserve exactly 162 checks and the same initial candidate menu, still prioritizing an unvisited fossil target, but refresh remaining scores after each accepted change in line headroom and unit quantities. Relative to static diversified order, 3/24 cost wins, no loss, median zero, EUR 14,761 total and 77.76 t direct CO2 saved (two emission wins), zonal ENS invariant. Warm +13.11 ms paired median/+83.87 ms p90. Not retained. This makes the case for evaluating a wider structural move earlier, rather than spending on dynamic reranking of the last eight shutdown candidates.

Apply exact tree clearing before subsequent planning, Dec 5 22:08 UTC (benchmark_native_early_exact_clear.py, early_exact_clear_dev_871623). Return the exactly cleared initial learned plan (instead of the raw greedy decode) to the same downstream hybrid, then use identical final clearing and diverse nuclear shutdown. On 24 development trees, raw treatment is 12 cost wins and 12 losses (paired median EUR -214,341; total -EUR 8.10m). Hourly-cleared direct CO2 is safe at the location of intervention, not after full replay: 13 final CO2 increases (median +90.74 t) and five system ENS increases. Warm -46.58 ms median/+43.76 ms p90, proposal ceiling same but slight differences in realized last pair queue (+6 checks total). A strong, mixed operating-point lever, not an always-on improvement; large early objective changes are mostly erased downstream. Freeze a fallback policy that shares initial decode and accepts early replay only after comparing cost, direct CO2, and every zone-hour ENS to the full baseline.

Independent early-clearing guard, Dec 5 22:11 UTC (benchmark_native_early_exact_guard.py, early_exact_guard_blind_871674). Freeze same initial decode and two complete downstream arms, finance and direct CO2 gate plus every zone-hour ENS no worse, without external labels. On 24 further critical trees of 183--210 zones, only two pass with gains against strongest late-only plan: EUR 370,585 and 256.53 t direct CO2 saved in total; other 22 unchanged, zero paired median all quality metrics. Gross market exchanges unchanged. Warm +309 ms median/+628 ms p90, slower in every case. Not promoted. Disentangle narrower earlier flow-only, nuclear-only, and full thermal-plus-nuclear reclearing before distilling any rule.

Early exact clearing action ablation, Dec 5 22:16 UTC (benchmark_native_early_clear_ablation.py, early_clear_ablation_dev_871623). Return exact revised initial plan to the same downstream trajectory, varying (a) early trade/renewable curtailment and disposal only, (b) also nuclear power, (c) both nuclear and thermal power. On the same 24 development trees, each arm wins 12 costs/loses 12. First two median cost EUR +22,684, direct CO2 +267 t, three ENS increases each. Fully coupled median EUR -214,341, direct CO2 +90.7 t, five ENS increases. Adding thermal change over nuclear-only gives -EUR 14,899 paired median, but raises total ENS on seven cases and direct carbon on ten. Downstream effects are not controlled by restricting the earlier redispatch to clean assets. On historical development raw/early traces, immediate clearing objective gain and final cost reduction have Spearman 0.64; five outcomes are eligible by system-wide service and carbon, three of five among the eight largest early gains. Raw objective improvement is an internal screening feature, mostly avoided spill penalties, not attainable operating savings. Freeze >=EUR 40m screening threshold for these grid sizes and keep exact end guard; evaluate against guard-all and baseline on another cohort.

Early-branch economic prefilter, Dec 5 22:20 UTC (benchmark_native_early_priced_gate.py, early_priced_gate_blind_871675). An earlier optimization of the initial decode is considered only when its internal objective drops by at least EUR 40m; this is a frozen development-scale diagnostic, mostly securing spill penalties rather than delivered savings. Actual final compare keeps the full zonal ENS/carbon/cost guard, same baseline, no external labels. On another 24 critical trees of 183--211 zones, run both on 24 without filter or just six with filter. Guard-all admits four wins worth EUR 2.441m and 1,005 t direct CO2; filter admits only one worth EUR 1.059m and 68.3 t, leaving three useful improvements and 937 t unrealized. Service unchanged in all arms, medians zero. Filter warm -286 ms paired median/-38.8 ms p90 vs guard-all, slower vs original single branch by +64ms median/+653ms p90. Rejected as a default. Test localized early reclearing inside stable transmission separators to reduce path dependence rather than screening full global replays by a weak aggregate proxy.

Persistent transmission separators in early clearing, Dec 5 22:24 UTC (benchmark_native_early_clear_separator.py, early_clear_separator_dev_871623). Hold baseline signed exchange schedules on a median 24 persistently saturated edges and rerun otherwise identical initial and final planning. Against no early clearing, costs improve on 15/24, worsen on nine, median EUR -100,626, but five total ENS increases and 13 direct CO2 increases (median +14.7 t). Against unrestricted early clearing, median EUR +38,917 and -136.5 t, one service regression. Warm -63.92 ms median/+30.45ms p90 vs no early clearing, not a quality-safe speed gain. Fixed cuts at the initial stage alone do not ensure downstream local feasibility or quality dominance. Next splice whole audited regional plans using identical final boundary transfers and explicit endpoint balance repair; retain exact local ENS/carbon and independent final audit.

Audited component splice after full planning, Dec 5 22:28 UTC (benchmark_native_early_component_splice.py, early_component_splice_dev_871623). Build the complete unmodified and early-redispatch schedules; partition using persistently saturated edges. Retain the incumbent transfer on the segment boundaries. Replace selected components with whole day asset trajectories from the alternative, repairing only renewable curtailment and local slack at cut endpoints. Require locally no greater ENS or fossil generation and cost lower, then require independent feasibility and no worse CO2 or zonal-hourly ENS than best complete branch. On 24 development trees, the splice delivers 13 incremental cost gains versus the two-complete-plan guard; -EUR 1.282m aggregate, EUR 24.7 median, 2,089 t direct CO2 and 71.9 MWh ENS lower in aggregate; no regressions or audit rejects; 17 components accepted. Additional warm +70.83 ms median/+213.37 ms p90 over both-branch guard. Against late-only baseline 16 wins, EUR 4,594 paired median and +448 ms warm median. Freeze protocol for further extreme trees, not a practical replacement yet.

Component splice on independent critical networks, Dec 5 22:34 UTC (early_component_splice_blind_871676). Frozen cuts and reconcile, 24 new trees 179--212 zones. Against selecting the better whole plan, 10 cost wins, 14 ties, no regressions: total EUR 322,502 and 1,620 t direct CO2 saved, both paired medians zero, ENS unchanged within numerical precision, 16 components accepted and zero audit rejections. Against strongest single pass, 14 cost wins, total EUR 910,286 and 3,603 t, paired median EUR 50.42; warm +371 ms median/+789 ms p90. Warm difference against the already-computed two-plan comparator has indices -19.56 ms median/+142.78 ms p90, no proven acceleration. Matched independent benefit for a subset, not evidence that the extra global branch is worth its runtime. Next allow connected pairs to take compatible alternative boundary trajectories at the same local trial ceiling.

Coordinated exchanges across selected adjacent components, Dec 5 22:39 UTC (benchmark_native_early_connected_splice.py, early_connected_splice_dev_871623). Build exact same two source schedules and original safe splice, then test eight additional pairs per case under both optional alternative matching boundary exchange and incumbent-only boundary. Fixed replay changes no outcomes. Exchange arm changes four of 24, EUR 142,453 and 242 t direct CO2 saved in total, medians zero, ENS unchanged within tolerance, zero audit rejects, 192 pair checks each. Warm -16.51 ms paired median/+109.75 ms p90 versus fixed-pair search, no acceleration claim. Do not retain incremental pair search until alternative source branches can be produced cheaply. Next capture already calculated alternate branches from baseline trajectory selection without another whole-day replay.

Reuse already-computed losing branch, Dec 5 22:44 UTC (benchmark_native_existing_branch_splice.py, existing_branch_splice_dev_871623). Ten of 24 developmental trees have a distinct discarded internal plan. Reuse it directly for boundary-safe splice or first apply the same final clearing and diverse shutdown considered for returned plan. Neither mode changes cost, CO2 or service on any of the 24. Added warm +5.78ms/+128.6ms p90 for direct reuse; +1.77ms/+119.0ms p90 for full tail, no benefit. The alternate created by early reclearing is sufficiently different in some cases, unlike the usual losing branches. Reprioritize the main gap: on the very same 100+100 archived cases, median additional monetary savings needed to be within 5 percent of the individual HiGHS incumbent are EUR 5,468,866 High and EUR 8,954,969 Mathematician: median(max(0,c_hybrid-c_HiGHS-0.05*abs(c_HiGHS))). Negative references (net export profits) on 90/100 and 100/100, rank calculation handles the sign and none have abs reference below EUR 100,000. The target gap is not a near-zero denominator artifact. Test market-compatible root schedule changes under strictly bounded newly freed fossil allowance.

Updated market-gap accounting, Dec 5 22:46 UTC (forensic_native_updated_market_gap.py). Match all 200 older audited cost decompositions to their same historical full schedules by exact cost gap, then update signed tariff effect using new audited gross buys and sales at native tariff 0.9*price_cap. Share mediated by trade (median of per-case signed shares): 60.0 percent High and 66.6 percent Mathematician. Median trade portions EUR 4.325m and 7.161m, nontrade portions EUR 2.641m and 3.964m; these separate medians are not additive. Hypothetically if the entire residual to 5 percent were filled by extra electricity trade at zero additional production cost, additional median volumes would be 4.767 and 7.325 GWh per episode. These are trade-only equivalents at the same tariff, not delivered improvements or a feasible physical requirement if other operating costs fall.

Root commercial fossil-credit splits after strongest frozen replay, Dec 5 22:47 UTC (benchmark_native_market_credit_split.py, market_credit_split_dev_871623). Recompute physical credits after exact clearing and diverse nuclear shutdown, then compare one root startup or uprate with split budget and sequential starts, using no more than 90 percent of new credit. New credit discernible on just 1/24 development grids (53.17 MWh, EUR 12,721 and 38.28 t saved by the credit extraction itself); none can support profitable extra market output, even with 26 split-stage probes in the only eligible case. Service unchanged, median quality zero. Do not retain. Next compare paired independent-hour nuclear export against a day-wide ramp envelope for symmetric signed market exchange, on the same initial physical schedule.

Day-wide nuclear export and binding constraints, Dec 5 22:53 UTC (benchmark_native_market_nuclear_day.py and forensic_native_nuclear_market_headroom.py). Forward/backward ramp envelope matched integer enumeration on 500 small four-hour examples. On 24 native development grids, same 397 eligible donor checks, neither independent-hour nor whole-day projection produces any net trade, cost, CO2 or service change. Signed tree residual capacity is already the binding limit before nuclear ramps. Median nominal nuclear room 284.44 GWh, recorded local surplus/curtailment 168.68 GWh; if no internal constraints, external cap could receive all candidate nuclear power. The tree cut bound for additional clean export at fixed baseline dispatch is zero on all 24. Verified also on a hash-preselected archived 12+12 High/Mathematician: median 265.68 GWh unused nuclear and 43.88 GWh local spill, zero reachable from either resource or both together. This directional residual result does not imply no export improvement through coordinated changes to the initial dispatch. The external market-equivalent limit is not binding at any hour in these two groups. Test an economic frontier reinvesting some already measured nuclear-for-fossil substitution credits downstream, with explicit reference guard and no deployment improvement claim if emissions increase against the last stage.

Commercial frontier using already verified fuel reductions, Dec 5 22:57 UTC (benchmark_native_market_diverse_frontier.py, market_diverse_frontier_dev_871623). Reinvest up to 25/50/90 percent of actual fossil fuel saved by the newly diversified shutoff pass in a root plant displacing net imports or raising exports, never exceeding direct fossil generation before that shutoff pass. At 25/50/90 percent: cost wins 7/9/10 of 24, EUR 806k/1.781m/2.701m lower in aggregate; direct CO2 versus keeping all savings rises by 479/1,147/1,909 t. 90 percent arm adds 2.651 GWh over 24 physically audited days, no service change, median costs and CO2 differences zero. Warm +/− small medians and ~94ms positive p90 for 90 percent versus no spending, not a time claim. These variants are tradeoffs versus latest lowest-carbon baseline; not a joint improvement and not retained as default. Reallocation can improve commercial throughput without surpassing the older carbon baseline but does not show how to beat the current one on both metrics.

Export attribution with the strongest frozen hybrid, Dec 5 23:01 UTC (forensic_native_current_market_region.py; native_current_market_region_24_v1). On a hash-preselected 12 High and 12 Mathematician cases from the 200-case archive, rebuilt hybrid cost and 600 s audited HiGHS incumbent costs match the archived entries. For each hour form the market-side component by stopping at the first edge saturated toward the market in the hybrid; signed balance closes to 0.001 MW. In hours with an increase, median per-episode additional HiGHS net exports are 3.069/5.706 GWh, all from selling more in hours without baseline imports at the median. Median additional fossil production in the market-connected component is 2.601/5.522 GWh and additional hydro 0.440/0.137 GWh; separate medians are not additive. Median change in imports into this component across the cut is numerically zero in both groups, and the median component contains one zone. This explains the local source, not a causal license to burn more fuel or a measure of whole-system CO2. Reference dispatch remains strictly diagnostic. Next distinguish how much local fossil increase accompanies lower fossil production elsewhere versus new net emissions, preserving case pairing and the native direct CO2 factor.

Matched fossil relocation, Dec 5 23:03 UTC (forensic_native_current_market_region.py; native_current_market_fossil_pair_24_v1). On those same 12+12 cases, median added fossil output at the market node is 2.783/5.628 GWh High/Mathematician and is in hybrid-off hours at the median (median extra output when both are on is zero). Signed reduction everywhere else is 9.941/15.033 GWh; specifically during hours the market-node fossil increases, the rest of the system reduces 8.586/15.033 GWh. Whole-day net fossil reduction median 6.458/11.599 GWh. The gross reductions outside the hub overwhelmingly come from hours with the reference unit off (2.694e4/4.337e4 MWh), but increases at other non-root units offset much of those reductions. This is diagnostic only and does not imply the external schedule is replicable. Next test an added pool of up to four ramp-safe nuclear sources routed together toward one fossil group, against a matched one-source correction and the strongest unaltered hybrid. The same eight target groups are tried with either move; shared flow capacity is consumed only once.

Routed nuclear pool for local fossil shutdown, Dec 5 23:07 UTC (benchmark_native_nuclear_donor_pool.py; native_nuclear_donor_pool_dev_871623). Compare one versus up to four nuclear sources operating simultaneously to replace one fossil group, same 148 target checks (at most eight per case), route length cap 14, after strongest frozen replay. Independent one-sided ramp constraints bound each donor; the per-hour pool consumes signed tree headroom only once, and the same 13-state fossil-trajectory checks are run in both arms. Four-source arm changes no cost, direct CO2, ENS or market outcome relative to one source across 24 development trees, and never opens a fully covered hour unavailable to a single selected source. Both give four gains versus no added pass (EUR 67,994 and 373.69 t direct CO2 in total, medians zero, ENS exact), replacing 519 MWh fossil; one-source adds 27.90 ms warm median and 255.45 ms paired p90. Not retained by default. Next use an identical physical shortlist to test additional renewable spillage and unused nuclear independently and jointly, comparing to both no additional pass and the single-donor correction.

Routed surplus and nuclear for whole-group substitutions, Dec 5 23:13 UTC (benchmark_native_clean_donor_mix.py, native_clean_donor_mix_dev_871623). Charge each signed link only once; use unused wind/solar, disposal relief, and conservative ramp-feasible nuclear budgets from the same frozen dispatch. The 13-state local trajectory validates fossil start/stop/ramp transitions and returns a proportional amount from certified sources. Three source-type arms share the same 166 target checks and four-source ceiling across 24 development trees. Combined vs no additional pass: 10 lower-cost/lower-direct-CO2 cases, none worse, total EUR 1.190m and 4,627 t saved, median zero, 6.426 GWh fossil replaced, exact zone-hour ENS, unchanged trade, +6.94 ms median/+73.81 ms p90 paired warm. Against the surplus/disposal-only control, 3 gains, no losses, EUR 49,317 /194.4 t total, zero medians, unchanged service, -2.59 ms median/+71.67 ms p90 (not a speed gain). Surplus/disposal alone accounts for most of the benefit: EUR 1.141m and 4,432 t total, 8 cases. Against previous additional nuclear-only one-donor pass, 9 wins/1 loss, EUR 1.122m /4,253 t total; the shortlist differs so this is not the source ablation. Freeze code and run independent seed 871677. Do not select rules on this test or conflate disposal relief with renewable recovery until resource volumes are isolated.

Routed surplus intervention on independent critical networks, Dec 5 23:18 UTC (native_clean_donor_mix_blind_871677). Same frozen rule/comparators on 24 new trees (182--209 zones). Surplus/disposal only: 6 cost and direct-CO2 gains, 18 ties, EUR 414,096 and 1,788.48 t saved in total, medians zero, 2.484 GWh fossil replaced, exact ENS and unchanged trade, 169 target checks, paired end-to-end warm -1.75ms/+33.74ms p90 (no demonstrated acceleration). Combined: 7/24 costs and CO2 improve vs base; EUR 431,189/1,866.24 t total, zero medians, unchanged service/trade, warm -31.61ms median/+77.85ms p90 (positive tail, no speed claim). Added nuclear over surplus alone yields only one gain EUR 17,092/77.76 t, with +10.54ms median/+76.51ms p90; both have exactly 169 target checks. Retain surplus only as a reproducible small physical improvement to test for distillation, not a default solver replacement. The distillation student is now training solely on development traces, predicting discrete 24h fossil correction trajectories; the teacher DP will be excluded from student inference. Verify on a third disjoint seed.

Distilled surplus correction and programmed unary mask, Dec 5 23:26 UTC (benchmark_native_clean_donor_student.py, native_clean_donor_student_surplus_v1, blind seed 871678). Freeze 480 physical whole-day trajectories with 213 changed hour states, from 24 development trees. No HiGHS labels; route caps and source allocation are shared physical routines and 24x13 local actions come directly from the learned model rather than from the teacher trajectory DP. Independent 24 grids 180--212 zones: teacher eight cost gains, EUR 623,163 and 2,488 t direct CO2 saved in total vs unchanged base, medians zero. Student recovers EUR 201,853 (32.4%) and 816.48 t (32.8%) of those aggregate savings. At 167 equal student candidate checks, 28 nonzero sequences proposed and 21 rejected by independent feasibility. Fixed unary ReLU min/cap mask drops invalid proposals before audit and raises recovered savings by EUR 29,758 and 155.52 t (two improved cases, no losses), to EUR 231,611 (37.2%) and 972 t (39.1%) vs base. This arm proposes 14, rejects five, improves five of the 24 grids vs base, eight losses to teacher. Paired warm vs teacher: student -14.10ms median/+131.45ms p90; programmed -1.63ms/+142.21ms, no speedup established. ENS unchanged in every arm. Thus local capacity physics helps but current learning is not a replacement for the rule. Next test an exact fixed-weight transition-viability decoder separate from physical teacher optimization, with fixed-only and student-only controls on fresh seed 871679.

Programmed feasible transitions versus learned corrections, Dec 5 23:34 UTC (benchmark_native_clean_donor_programmed_decoder.py, native_clean_donor_programmed_decoder_blind_871679). Fourth separate 24-tree cohort; reuse the frozen 480-target student with no tuning. Fixed affine/ReLU ramp, start and stop violation tests determine Boolean day-long viability, then select either the best viable learned score or a greedy physical marginal score. No teacher objective dynamic program in either variant. At 169 matched targets, raw student proposes 35 nonzero profiles, rejects 29 and accepts six. Learned + hardwired transitions proposes 17 and rejects none, saving EUR 224,010 and 1,049.76 t direct CO2 more than raw student (5 wins, no losses), paired warm +4.06 ms median/+68.09 ms p90. It recovers EUR 385,439 and 1,905.12 t relative to the unchanged hybrid (6 wins), only 38.7 percent of the teacher aggregate cost gains. The greedy programmed-only arm matches teacher cost, direct CO2 and ENS on every scenario (EUR 996,750 and 4,899.49 t saved vs base; 11 gains, 13 ties), 36 accepted, no feasibility rejects. Timing vs teacher -4.07ms median/+59.49ms p90 does not establish a speedup, especially because replay paused and then resumed between cases (all arms paired within case). Thus the gain here is attributable to physical scoring and trajectory rules, not learning. Next decompose recovered surplus by source and test a fast certificate before the original exact teacher fallback; this avoids committing to global exactness of the observed greedy match.

Routed surplus source accounting, Dec 5 23:35 UTC (forensic_native_routed_surplus_sources.py; native_routed_surplus_sources_blind_871677). Reconstruct the exact audited independent teacher cases; energy and reported cost differences close against same saved plans. The 2,484 MWh fossil displacement in the surplus-only variant is entirely curtailed renewable reclamation: 2,252.90 MWh wind (90.70%), 231.10 MWh solar, zero recovery of disposal slack. Savings are EUR 467,887 variable fossil cost plus 26,055 less curtailment penalty minus 79,845 additional startup cost. There are 37 fewer thermal unit-hours on (shorter or split run intervals, despite greater startup cost). At most 684 MWh of reclaimed renewables coincide with lower fossil output at the same zone and hour; therefore at least 1,800 MWh have to move interzonally in the aggregate accounting. The nuclear add-on sources another 81.99 MWh nuclear and 26.01 MWh wind. This is a physical result. A certified early shortcut for local scheduling now being tested keeps the same rule and falls back whenever reachability, independent energy optimum or lower-bound minimum starts is not certified.

Certified surplus-dispatch fast path, Dec 5 23:38 UTC (benchmark_native_clean_donor_certified_fast.py; native_clean_donor_certified_fast_871679). The fast path selects the least-cost energy action in each hour and accepts exactly when its transitions are feasible and startup count attains a lower bound implied by forced on/off hours; ties and other cases go to the original trajectory solver. On the same 24 extreme trees it certifies 98/169 targets and reproduces all final physical controls (quantities, flows and trade), costs, direct CO2 and ENS. Paired warm full-chain difference -6.18 ms median/+7.91 ms p90, correction-stage -0.020 ms median/+0.260 ms p90, 13 of 24 stages faster, no meaningful acceleration. Next test lazy surplus reads only on the four selected paths, independent of this proof.

Lazy surplus offers, Dec 5 23:42 UTC (benchmark_native_clean_donor_offer_fast.py; native_clean_donor_offer_fast_871679). For the surplus-only rule, read current disposed/wind/solar quantities only on four preselected paths. Remove whole-grid nuclear capacity evaluation and skip paths with no offer without changing priorities, chosen states, or audit. The 24 physical plans match exactly at 169 target checks. The local rule stage is faster in 22/24, warm paired median 2.21 ms saved with p90 0.153 ms saved. End-to-end median 9.74 ms saved but paired p90 62.29 ms slower; the whole-chain timing is not robust. Retain the source-local implementation for subsequent tests. Next same-check ranking prefers fully coverable shutdown windows and accounts for restart cost; if there is no incremental gain, separately test whether the original four routes cap the recoverable wind resource.

Rerank surplus substitutions by fully feasible shutdown windows, Dec 5 23:46 UTC (benchmark_native_clean_donor_cover_rank.py, native_clean_donor_cover_rank_dev_871623). From the same physical set, estimate positive avoided fuel and restart effects for fully covered intervals. Ignore windows blocked by incumbent power at adjacent hours, with secondary score for partial output reductions. At most 32 target summaries and exactly the same 166 expensive local checks as the original donor-first ranking on 24 development trees. Rerank yields nine joint cost and direct-CO2 wins, no regressions: EUR 548,614 and 1,866.24 t direct CO2 lower aggregate; both paired medians zero, exact zone-hour ENS. Warm full-chain -1.76 ms median/+86.00ms p90, rule stage +0.103ms median/+0.901ms p90. Freeze physical parameters; launched fresh 871680 validation and will not tune on its outcomes. This improvement is from decision prioritization, not learning; compare a distilled prioritizer only after checking transfer.

Rerank surplus substitutions on new critical networks, Dec 5 23:54 UTC (native_clean_donor_cover_rank_blind_871680). Frozen schedule coverage score transferred to 24 previously unseen 182--210-zone grids at the same 167 expensive trajectory checks. Six joint cost/direct-CO2 gains and 18 ties vs donor-first ranking, aggregate EUR 381,208 and 1,477.89 t lower, zero medians, exact zonal hourly ENS. Warm correction stage paired +0.016ms median/+0.472ms p90 and full chain -1.34ms/+14.45ms: no significant speed effect. Adjacent simulated cases were not timed together; executor disconnected and resumed from eight complete results. Next distill the ranking only, not the physical dispatch, to separate target choice from safe execution: 480 development targets, 120 with positive score. Also implement equivalent fixed-ReLU/max-plus prefix recurrence and confirm identical scores to the explicit interval scan on all 480 training targets. Test physical old, exact scan, learned ranking, fixed recurrence, and learned residual over fixed scorer in a separate cohort 871681. The HiGHS comparisons remain offline-only; prepare an archived 200-case gap replay of the guarded physical variant.

Distilled shutdown ranking versus programmed interval score, Dec 6 00:01 UTC (benchmark_native_clean_donor_rank_student.py, native_clean_donor_rank_student_v1, independent 871681). On 24 new 183--211-zone trees at 153 common expensive checks, coverage rank saves EUR 787,295 and 3,114.04 t direct CO2 vs donor-first rank (eight wins, no losses, zero medians, exact zonal hourly ENS). The independently programmed linear-time max-plus recurrence exactly reproduces cost, emissions, service, fossil MWh, removed unit-hours and check counts on all 24. Local-stage difference -0.060ms paired median/+0.156ms p90 and full-chain -21.71ms/+68.10ms do not establish robust savings. Learned rank alone falls behind the physical coverage rule on eight days (EUR 675,901 and 2,726.48 t worse in total; EUR 111,394 gained vs donor-first, 14.1 percent of coverage gain). Adding the learned residual to fixed score yields one gain, one loss, EUR 14,721 and 41.34 t worse overall, plus 1.41ms median at the rule stage. No ENS changes. Keep fixed physical score, not learned residual. Independent offline archive replay now checks implications on 200 scenario-matched High/Mathematician cases; no solver labels used for design, fitting or application.

Surplus ranking against the 200 archived HiGHS runs, Dec 6 00:05 UTC (forensic_native_surplus_cover_archive.py, native_surplus_cover_archive_200_v1). On 100 identical High and 100 identical Mathematician cases, verify the baseline replay and retain the same 600s HiGHS incumbent references (16 and 6 proven optimal); no solver calls or training use. Guarded coverage and plain coverage produced identical cost, ENS and direct CO2 everywhere. Against baseline without any surplus-shutdown pass, use surplus plus coverage and save EUR 1.579m in High and EUR 0.709m in Mathematician, with 33 and 20 cost/direct-CO2 wins and no losses; paired savings medians zero, exact ENS. The corresponding direct CO2 totals are 7,604 t and 2,852 t. Against old surplus donor-first, coverage gains on 31/17 cases, EUR 647k/555k and 3,230/2,152 t in total, no losses. Median cost difference relative to same incumbent: High 27.090% -> 26.708% -> 26.539%; Mathematician 28.656% in all three. p90 High 149.811% -> 146.249%, Mathematician unchanged 83.666%. One case per family within 5%; only the High case is certified versus a proven optimum (no saved continuous lower-bound value in these files). This is evaluation on the archived, not a fresh prospective benchmark; no timings inferred. The target is not met. Next test dynamic reprioritization only after affected routes or donor sources actually change, at equal expensive checks.

Affected-route shutdown score refresh, Dec 6 00:08 UTC (benchmark_native_clean_donor_rank_refresh.py, native_clean_donor_rank_refresh_dev_871623). After an accepted change, refresh remaining candidate scores only if one of its possible source nodes or path edges actually changed. This exactly matches full refresh across 24 developmental trees (all controls and flows checked) while using 119 instead of 1,442 re-scores. Against static ranking at identical 166 expensive checks: three cost gains, two direct-CO2 gains, no losses; EUR 55,799 and 194.4 t lower aggregate, 270 MWh shifted, exact zonal hourly ENS, medians zero. Warm rule-stage +0.161ms median/+0.510ms p90 vs static; -0.049ms/+0.084ms p90 vs full refresh. Entire warm-chain pair distributions show no robust speedup. Sparse refresh is plausible but has minor value and is not promoted before independent evidence. Next keep same coverage-ranked groups and compare four, eight, and all renewable routes within the existing path radius.

Surplus donor width at fixed target rank and path radius, Dec 6 00:14 UTC (benchmark_native_clean_donor_wide_sources.py, native_clean_donor_wide_sources_dev_871623). At 166 common optimal local trajectory checks and the same coverage-ranked groups, four, eight, and all initially positive donor routes within radius 14 are compared on 24 development trees. Eight yields two cost and CO2 gains and zero losses: EUR 124,879 and 388.8 t saved in total, ENS identical, 540 MWh fossil displaced. Uncapping adds EUR 12,920 and 38.88 t on one of those two, so only two changed scenarios overall (EUR 137,799 and 427.68 t aggregate, both medians zero). Warm correction-stage differences from four routes +0.037/+0.100ms medians and +0.378/+1.267ms p90 for eight/all; no robust whole-chain speed increase. This is a scope-limited result, not a proof all possible renewable rerouting is exhausted. Next bound the remaining opportunity with exact single-commodity residual-tree matching across all thermal sinks simultaneously, with temporal constraints relaxed as a diagnostic only.

Remaining clean-to-fossil substitution bound, Dec 6 00:17 UTC (forensic_native_remaining_clean_match.py, native_remaining_clean_match_archive_24_v1). Bottom-up signed residual tree matching serves multiple fossil sinks from unused clean sources, independent of source-list width, exact in the per-hour single commodity relaxation. Independent integer augmenting-path comparator agrees on 500 random asymmetric residual trees. Rebuild and verify saved coverage plan for hash-preselected 12 High and 12 Mathematician cases. Per-episode medians including otherwise unused disposal: nominal wind+solar+disposal inventories 57.62/42.51 GWh, and nuclear nameplate room 182.70/331.61 GWh, but only 0.708/0.908 GWh otherwise unused renewables (and disposal) can replace active fossil even if each hour can freely turn off units. Including all nominal nuclear room raises optimistic match to only 1.431/1.735 GWh. If keeping fossil above the stable minimum of current committed units, relaxed simultaneous clean substitution drops to 29.84 MWh High and numerically zero Math. This is a fixed-base-redispatch diagnostic; ignores ramp, start costs and temporal feasibility and neither values changes in other energy assets nor implies network-wide optimum. It shows why path-list refinement alone is unlikely to remove the large final gap. Next feed shutdown windows already verified in the final surplus schedule back to the initial scheduling stage, alongside the old early-prefix echo control, both allowed one extra complete run and guarded on cost, exact zonal hourly ENS and direct CO2.

Feedback from final surplus shutdowns to initial commitment, Dec 6 00:23 UTC (benchmark_native_coverage_echo.py, native_coverage_echo_dev_871623). Replay the initial plan once after suppressing up to eight intervals from audited final surplus shutdowns, preserve the unchanged full hybrid as comparator and choose the alternative only if cost improves without worse direct CO2 or zonal-hourly ENS. Across 24 development trees, terminal echo launched nine extra replays and improved three, EUR 332,562 and 2,006 t saved in total, medians zero, exact ENS, +71.0 ms warm median/+546.6 ms paired p90. Replaying preliminary-prefix actions launched 19 and also improved three, EUR 194,550 and 2,308 t total, +426.8 ms/+623.3 ms. Terminal echo vs preliminary has three cost wins/two losses, net direct CO2 increases by 302 t; not an overall dominance. Median evidence does not justify a default second full replay. Next estimate a clean-first advisory trajectory before commitments, use the routed unmet demand to influence early fossil choices and test it separately under the strongest baseline and four-metric safeguards.

Full clean-first advisory replay, Dec 6 00:28 UTC (benchmark_native_clean_first_dispatch.py, native_clean_first_dispatch_dev_871623_v2). Before the learned hybrid's main commit, construct a separate forecast with nonroot fossil requested off, retaining forced ramps, full native hydro/storage/nuclear dispatch and residual routing. Offer stable shutdown requests or these plus staying-on derates with 12 percent capacity margin; root requests unchanged. On the 24 development trees these broad shutdown requests change a median 815 unit-hours. The unguarded shutdown proposal costs EUR 620,226 more at the median and is costlier on 22/24; adding derates costs EUR 4.508m more median and is costlier on 23/24. After requiring lower cost, no worse zonal ENS and no worse direct CO2, the off variant retains only two EUR 174,218 total gains (one case most of it; 247 t direct CO2 and 34.59 MWh ENS lower total), and derate none. Guarded warm off overhead +513 ms median/+1,037 ms p90, no promotion. Next limit the same advisory signal to up to eight high-value windows with start/stop checks, either in one connected subtree or across the tree, to reduce cascading changes.

Budgets for early low-carbon commitment suggestions, Dec 6 00:36 UTC (benchmark_native_clean_first_local.py, native_clean_first_local_dev_871623). The same full trajectory advisory forecast contributes at most eight candidate intervals after checking baseline entry/exit ramp constraints, either in one connected root subtree or ranked across the grid. This reduces median edited unit-hours from 814.5 to 163.5/168. Raw cross-grid median extra cost falls from EUR 620k to EUR 22k but costs still rise on 14/24 before an independent no-worse guard. Under that guard, one subtree improves six plans, EUR 617,790 and 4,799 t direct CO2 saved in total, ENS unchanged. Ranking up to eight intervals across the grid improves seven, EUR 2,166,967 and 7,299.62 t lower total with 64.01 MWh less ENS, no regressions, cost and emissions medians zero. Warm overhead of ranked arm +546.2ms median/+1,025.8ms p90 for one full alternate replay. It is not a cheap default; validation launched on a frozen independent seed 871682. If it transfers, test a cheap pre-specified gate, not another unconditional replay.

Frozen early clean-first localized replay on independent grids, Dec 6 00:45 UTC (native_clean_first_local_blind_871682). Twenty-four new 180--209-zone extreme trees. Limiting the advice to either one subtree or eight ranked intervals across the grid helps only the same single case. Ranked saves EUR 224,858 and 1,060.66 t direct CO2, subtree EUR 68,981 and 388.96 t; ENS exactly unchanged in both, paired medians zero, no guarded regressions. Ranked warm overhead +677.67ms median/+1,135.56ms p90; raw cost rises on 15/24 before filtering. The broad variant saves EUR 9 on one other case. This is a material deceleration with very sparse quality gain; no default or distillation, and the development result does not transfer widely. Next test initial allocation of hydropower before running any thermal commitment corrections, keeping reservoir balance and endpoint fixed for the advisory trajectory.

Early reserve of water from surplus hours, Dec 6 00:48 UTC (benchmark_native_early_water_reserve.py, native_early_water_reserve_dev_871623). A fixed release profile borrows water from a low-value hour with local spill, reserving it for later local or routed electricity demand; pinning it in the first physical decode exactly realizes the proposed profile and preserves the ending volume. Local and routed interventions move 1.602 and 9.520 GWh of hydro in the initial decode respectively, but both yield zero change in final net cost, direct CO2, ENS or trade on all 24 development trees, even before the final dominance guard. Extra replay adds 448/488 ms median warm. This is a pipeline-level null, not evidence that reallocating water has no value: downstream thermal redecodes may erase the first-only pin when they reconstruct from signals. Compare a persistent pin through those redecodes and audit final water differences before deciding; early storage using shared control signals is running separately and sequentially.

Early reserve for batteries from otherwise unused output, Dec 6 00:57 UTC (benchmark_native_early_local_storage.py, native_early_local_storage_dev_871623_v2). Schedule at most one early charge/later discharge pair per local battery in the advisory decode, retaining calendar state of charge with charge/discharge efficiency and retention; drop batteries whose requested profile clips rather than keeping a different final inventory. Carry the retained battery power signal through later decoding. On 24 development trees, locally sourced advisory cycles insert 26.852 GWh aggregate charging (median 1.051 GWh). With final exact physical and dominance guard, costs improve six cases, direct CO2 five, ENS two, no adverse change: EUR 982,501, 1,339.63 t and 103.65 MWh saved total, medians zero, +837.97ms median/+1,095.66ms p90 warm for second replay. Allowing interzone routing raises charging to 79.231 GWh advisory but retains only three cost gains (EUR 135,759 and 3,925.70 t total, service unchanged to tolerance), with a lower cost gain and higher aggregate CO2 savings than local: no dominance. The retained outcomes are not evidence that all proposed charge survives late resource scheduling. Freeze both branches on independent 871683; do not promote before validation or robust latency gains.

Early battery reserve on 24 frozen independent extremes, Dec 6 01:00 UTC (native_early_local_storage_blind_871683, 183--211 zones). Relative to the full unchanged hybrid, local charging improved cost in five scenarios (EUR 196,559 total) and direct CO2 in two (471.43 t total), with unchanged energy not served within 1e-6 MWh. Paired quality medians were zero; warm latency increased by 465 ms at the median and 743 ms at paired p90. Allowing interzonal charging improved one case, saving EUR 9,769 and 1,125.90 t of direct CO2 in total, with +501/+764 ms paired warm overhead. Neither variant is adopted or distilled; the local arm repeats some development savings but adds latency on all cases without a typical gain. Next run pins the advisory hydropower trajectory across repeated downstream decoding to distinguish overwriting from lack of useful opportunities.

Early water prescription through thermal redecodes, Dec 6 01:11 UTC (benchmark_native_early_water_persist.py, native_early_water_persist_dev_871623). The first-only prescription retimes 9.520 GWh of hydro in the initial decode, but produces zero final hydro or metric changes on all 24 development trees. Persisting the identical prescription across subsequent dispatch calls changes the unguarded final hydro trajectory on 23/24 (half-L1 aggregate 11.710 GWh). With the no-worse zonal-hourly ENS and direct-CO2 cost guard, five plans improve cost, four improve direct CO2, and aggregate savings are EUR 158,656 and 663.35 t; ENS is unchanged. Paired quality medians are zero and paired warm overhead is 573 ms median/936 ms p90. The unguarded cost rises on 14 cases, confirming that preserving the signal is necessary but not sufficient. Run the same paired arms on independently frozen seed 871684. No distillation or integration on the development result.

Early water prescription independent validation, Dec 6 01:20 UTC (native_early_water_persist_blind_871684, 24 trees with 183--211 zones). First-only injection schedules 9.034 GWh early but modifies just one final unguarded profile (21.74 MWh half-L1) and yields no guarded gains. Persisting the same input changes 23 unguarded final profiles (11.149 GWh half-L1); paired against the unchanged hybrid, guarded cost improves seven cases and direct CO2 five, EUR 125,905 and 861.24 t total, ENS unchanged within tolerance and paired quality medians zero. Warm overhead +504 ms median/+1,052 ms p90, no default integration. Next evaluate whether cheap observed proxies separate useful replays from unnecessary ones.

Retrospective early water trigger checks, Dec 6 01:22 UTC (forensic_native_early_water_gate.py). Any nonzero prescription requires replay in 23/24 on both cohorts. Requiring at least four affected reservoirs preserves EUR 157,335/158,656 on development but still reruns 18/24; validation retains EUR 106,700/125,905 and 852/861 t while rerunning 15/24. The 250 MWh volume cutoff gives the same validation selection. The Python check uses saved results, so the idealized median added time (396 ms on validation) excludes screening and is not measured end-to-end. Neither screen makes routine replay attractive. Next try a narrowly scoped reclear on an already built plan or a materially different coordination strategy, not another blind full replay.

Post-plan hydro retiming against the current strongest hybrid, Dec 6 01:40 UTC (benchmark_native_water_local_reclear.py, native_water_local_reclear_dev_871623). Reuse the same audited plan without rerunning the scheduler. At a donor hour replace routed reservoir output with otherwise unused renewable or disposal output, and at a recipient hour displace a ramp-feasible amount of already committed thermal generation, preserving final reservoir inventories. The existing thermal retime rule added after the stronger stack shifts 3,043 MWh and improves cost and direct CO2 on 12/24 pilot trees, EUR 561,639 and 2,190.92 t total; median paired savings EUR 218 and 0.80 t. ENS exactly unchanged. Added warm stage time including path preparation and audit is 40.77 ms median/64.77 ms p90, excluding the common planner. An advance-for-service rule makes no changes; two stage orders match thermal alone on all reported quality metrics. Validation on independent seed 871685 is running. This is a physical rule, not a learned gain.

Post-plan hydro local reclear independent validation, Dec 6 01:50 UTC (native_water_local_reclear_blind_871685). On 24 frozen 180--211-zone extreme trees, thermal replacement shifts 1,250.37 MWh of hydro, reducing cost and direct CO2 in 14 cases (EUR 232,082 and 900.27 t total; paired median EUR 3,189.85 and 13.03 t saved) without changing ENS. Extra warm adjustment including path prep and audit, excluding the common planner, is 59.18 ms median/73.79 ms p90. Service-only again changes nothing and either ordering with it reproduces the thermal metrics. Treat the physical kernel as teacher; generate traces on development 871623 for the current full hybrid, compare a distilled atom rank and quantity against the same 128-proposal deterministic score and unrestricted teacher on new seed 871686. No MILP or LP inputs; verify physical endpoints and audit. Fixed analytic weights tested separately once the student baseline is verified.

Post-plan hydro distillation, Dec 6 02:10 UTC (benchmark_native_water_local_distill.py, native_water_local_distill_v1). Exact audited physical trace generated after frozen strong plan; training labels represent 98.33 percent of teacher shifted volume on development 871623. Independent seed 871686, 24 trees, at most 128 matched candidate checks, common exact chronological feasibility decoder without teacher fallback. Full rule saves EUR 254,519 and 1,247.43 t direct CO2 against the unchanged plan (13 wins). Student saves EUR 226,879, 89.14 percent of full-rule savings, and 1,103.44 t. Deterministic equal-budget selection saves EUR 209,966 (82.50 percent) and 995.31 t. Student vs equal-budget deterministic: EUR 16,913 and 108.13 t additional aggregate gain, 4 material wins/2 losses/18 ties at EUR 1 tolerance, paired medians zero, ENS exactly unchanged. Against teacher the student costs EUR 27,640 more in aggregate and is not faster (timed kernel +0.122 ms median before common path prep and audit). Max physical audit residual 5.51e-10. Continue with a fixed ReLU clamp for the same selected proposals; no student promotion.

Post-plan hydro programmed feasibility clamps, Dec 6 02:20 UTC (benchmark_native_water_local_weights.py, native_water_local_weights_v1). Replace min reductions in hydraulic interval bounds and proposal quantity bounds by fixed ReLU weights [1,0]/[1,-1] then [1,-1] for nonnegative inputs (signed handling retained), with no learned adjustment to those weights. On 24 cases, with both distilled and deterministic ranking separately, fixed weights and conventional arithmetic produce identical plan and flow arrays, cost and move counts. Max physical audit residual 5.51e-10. Paired decoder-only median latency +1.95 microseconds with the student and +1.80 microseconds without it. Ranking, path construction and state updates were not compiled into the feedforward primitive. Keep full physical retime as strongest practical correction and replay it, without learning, against the 200 archived hard HiGHS comparisons.

Post-plan hydro on the 200-case archive, Dec 6 02:40 UTC (forensic_native_water_local_archive.py, native_water_local_archive_200_v2). The native UUID, family and HiGHS incumbent are paired on every case; the reconstructed baseline matches archived covered-surplus metrics. The audited hydraulic correction raises neither physical energy not served nor direct CO2 on any case. High: 97/100 cost and direct-CO2 wins, aggregate EUR 5,162,771 and 24,564.94 t, paired medians EUR 32,913 and 173.48 t; Mathematician: 65/100, aggregate EUR 1,300,150 and 4,665.35 t, medians EUR 5,848 and 19.51 t. Warm extra pass with path prep and audit, excluding common planner: High +22.8 ms median/44.4 ms p90, Math +21.7/44.0 ms. Against the 600-second archived feasible HiGHS incumbents, median gap moves 26.539 to 26.387 percent High and 28.656 to 28.617 percent Math; p90 146.249 to 143.484 and 83.666 to 83.661 percent. One out of 100 within 5 percent in each family, unchanged; 16 and 6 proven references in the respective cohorts, not enough to call the incumbent gap an optimality gap. Local adjustments have consistent but small leverage relative to the remaining target.

Post-plan demand recovery cancellation combined with hydro, Dec 6 02:50 UTC (benchmark_native_water_dr_interaction.py, native_water_dr_interaction_dev_871623). A second hydro pass improves only one case (EUR 2,479 and 15 t direct CO2 saved). Reducing deferrals that stranded clean output can instead supply, together with matched later recovery reductions, before the hydro pass saves EUR 566,718 and 15.25 t direct CO2 relative to one hydro pass. Nineteen of 24 cost improvements, two emissions improvements, no losses and exact unchanged ENS; median cost improvement EUR 8,676, median CO2 unchanged. Paired incremental warm step time +63.24 ms including path prep and audit (excludes common planner). Reverse order has same number of cost wins but EUR 11,269 less aggregate savings. Validate unchanged variants on seed 871687; cost value is not synonymous with CO2 reductions.

Post-plan demand recovery cancellation independent validation, Dec 6 03:00 UTC (native_water_dr_interaction_blind_871687). On 24 previously unseen large extreme trees, cancel-before-hydro gains EUR 235,416 in aggregate relative to a single water pass, 12 wins/12 ties, paired median EUR 66.72, direct CO2 reduction 3.03 t in one scenario, ENS exactly unchanged. Added warm step +80.94 ms median/+277.15 ms paired p90 incl path prep and audit, excluding common planner. Hydro-before-cancel gains EUR 233,343 with the same service and emissions at +97.08 ms median. A second hydro pass improves four cases, EUR 22,607 and 105.36 t, paired medians zero, +1.21 ms median. Do not retain indiscriminate demand cancellation as default. Try an exact chronological prescreen that checks minimum backlog and the donor corridor before enumerating receiver routes, while preserving the original decisions.

Early corridor and backlog screening of demand recovery cancellation, Dec 6 03:10 UTC (benchmark_native_water_dr_screen.py, native_water_dr_screen_dev_871623). Cache the minimum outstanding rebound for each interval, refresh after an accepted move, and reject blocked supply corridors before scanning recipient paths. Dev: all 24 cases reproduce audited cost, ENS, direct CO2, move count and hydro movement to 1e-8 tolerance. Cancellation-plus-hydro stage medians 98.28 ms original and 29.62 ms screened (paired median saving 67.57 ms, paired p90 difference -11.97 ms, faster on all 24). Includes path preparation and audit; common planning excluded. Full array equality is asserted separately on blinded seed 871688 before deeming decisions identical.

Early corridor/backlog prescreen independent validation, Dec 6 03:32 UTC (native_water_dr_screen_blind_871688, 24 new 182--209-zone extreme grids). Both variants produce bit-identical post-adjustment dispatch, deferral blocks, line and market arrays for every case; exact audit and metric equality. Compared with original cancellation plus hydro, prescreen accelerates combined stage in 24/24 cases (paired median -89.25 ms, paired p90 -13.32 ms; arm medians 133.53 to 36.42 ms). Includes path preparation and audit, not the common initial planner. Combined variant vs initial hybrid improves cost on 19 cases (EUR 889,709 aggregate), direct CO2 on 16 (1,803.85 t), and keeps ENS unchanged; this comparison does not isolate additional benefits vs hydro alone. Warm end-to-end interleaved comparison against single hydro and original combination launched on the same cohort.

End-to-end screened demand cancellation, Dec 6 03:40 UTC (native_water_dr_end_to_end_871688). Interleaved same-machine repeats on all 24 of seed 871688, from scenario load to audited plan. Against hydro alone, screened cancellation plus hydro saves EUR 450,069 total on 15/24, median EUR 4,958.77, no cost loss, exactly unchanged ENS and negligible direct CO2 difference (3.03 kg total). Paired warm e2e difference -3.51 ms median/+76.08 ms p90, 14 faster/10 slower; median within likely timing noise, not proof of speedup against hydro-only. Unscreened +66.71 ms median/+382.96 ms p90 vs hydro, same output arrays bit-for-bit as screened. Next distill per-zone cancellation teacher from strong hybrid on 871623 and compare learned and deterministic zone selection at same budget on fresh 871689, with programmed cap isolated.

Demand cancellation distillation, Dec 6 04:08 UTC (benchmark_native_water_dr_distill.py, native_water_dr_distill_v1; unseen 871689). A student predicts per-zone cancellation benefit from 156 solver-free training traces (136 positive). With a common cancellation decoder and hydro pass, student and physical ranking may each consider at most 12 zones. Unrestricted physical savings against single hydro are EUR 810,613 total (21/24 wins, EUR 23,464 paired median), 2.21 t net direct CO2 saved but a +8.21 t regression on one case; guard before adoption. Exact ENS unchanged for all variants; max audit residual 9.46e-8. At 12 zones the deterministic ranking captures EUR 671,150 (82.8 percent); the student EUR 623,084 (76.9 percent), tied on 17 and worse on seven, aggregate EUR 48,067 behind. Both capped arms have the same direct CO2 and ENS. The student adds +0.49 ms median/+7.49 ms p90 paired warm stage time (path features through hydro, not full inference). Analytic ReLU cap reproduces audited metrics and move counts in both arms without consistent stage speedup. Do not retain the learned ranking or the programmed cap here. The next target is structurally coupled reclearing rather than another ranking of already inexpensive deferral moves.

Nuclear/hydro relay with stronger comparator, Dec 6 04:13 UTC (benchmark_native_water_nuclear_bridge.py, native_water_nuclear_bridge_dev_871623). Start from frozen learned hybrid, then retain screened demand cancellation plus hydro only if it improves over hydro alone without worse direct CO2 or zonal-hourly ENS, and apply same-hour tree nuclear substitution to both arms. One and two additional sequential hydro/nuclear passes make no improvements in 24 development trees. The joint transfer supplies the existing hydro output with feasible nuclear at one hour and frees water to displace thermal at another, with separate congestion/ramp checks and unchanged terminal inventory, commitment, and exact zone-hour ENS. Two audited gains (255.24 MWh fossil displaced, EUR 37,593 and 183.77 t direct CO2 saved in aggregate; paired quality medians zero). Extra warm adjustment plus full audit against no extra pass is +18.76 ms median/+21.11 ms p90; stage timing minus one extra sequential pass is -0.38 ms paired median, too small to claim a material gain. This strengthens the earlier relay controls, not an independent replication. Sparse gains do not justify promotion or distillation; evaluate broader change in search space, not another ranker here.

Intertemporal hydro-to-fossil block, Dec 6 04:17 UTC (benchmark_native_water_block_bridge.py, native_water_block_bridge_dev_871623). A source outside the target interval replaces width times the per-hour hydro decrement; cumulative stock bounds are imposed with the exact prefix coefficient and audited on output. Synthetic exact check: thermal [4,7,10,7] with a 3 MW/hour ramp cannot lower its second hour in isolation, but a 4 MWh water transfer produces [4,5,8,7] at unchanged balance and end stock. On the same 24 development trees, a two-hour block without restrictions saves EUR 13,587 and 60.16 t direct on two cases, same cases as the stronger point transfer (EUR 37,593 and 183.77 t). A four-hour block and restricting two-hour blocks to separately ramp-blocked hours make no moves. Adding the restricted search after the point method changes no measured quality or move count, paired warm stage +0.42 ms median/+5.26 ms p90 including audit. ENS exactly unchanged in all arms. No native evidence to promote or distill. Consider changing early energy allocation across subtrees instead of exchanging a single reservoir on the existing final plan.

Discharge retiming with paired tree reclearing, Dec 6 04:24 UTC (benchmark_native_time_shift_discharge.py, native_time_shift_discharge_dev_871623). Reassign existing battery/pumped discharge between hours with mode, cycle cost, exponential retention, power/energy bounds and exact terminal state; independently check 180 forward/reverse state perturbations. At most 12 candidates ranked by deliverable price proxy, balance both hours by native merit with fixed hourly fossil cap. Same candidate hours and 282 actual checks for no-shift control and half-cap ranked arm. On 24 development trees no-shift clearing saves EUR 43,145 total in 13 cases and 0.88 t direct CO2; half-cap shift saves EUR 14,271 on nine, no direct CO2 change, ENS exactly unchanged in all arms. Half-cap wins six, loses ten vs no-shift, EUR 28,873 net behind with zero median; warm step incl candidate generation and audit +105.92 ms median / +138.08 ms p90 vs no extra pass, paired -25.10/+52.05 ms vs control. At full cap the shift saves less (EUR 12,785 total, six wins), chronological half-cap gains EUR 1,892. Do not retain or distill. Test separately whether a shared two-hour direct-carbon limit is less restrictive without worsening the total.

Two-hour pooled direct-carbon cap, Dec 6 04:27 UTC (native_merit_stack_external_pooled.py, benchmark_native_discharge_pooled.py, native_discharge_pooled_dev_871623). Use a shared merit price across the changed hours and blend feasible plans at the aggregate fossil cap, with identical bounded ramp/line dispatch and a common native direct factor. In an exact witness, hourly caps reject fossil [7,3] versus baseline [5,5]; the pooled cap accepts both unchanged aggregate fossil and exact balance. At 282 calls per variant on the same 24 development trees, discharge retiming with the pooled cap gains EUR 78.63 and 0.73 t direct CO2 vs hourly cap across three cost wins, no regressions, exact ENS. The rejected hourly constraint had bounded a real 117.96 MWh of gross thermal increase across accepted moves, but the paired reductions elsewhere do not bring material net value. No-shift control tied the hourly no-shift variant and still beats pooled retiming by EUR 28,795 aggregate (six retiming wins, ten losses). Paired warm stage vs hourly shifted arm -1.28 ms median/+88.47 ms p90 including candidate generation and audit; no speed claim. Do not retain or distill.

Conditional dispatch margins, Dec 6 04:36 UTC (forensic_native_dispatch_margins.py, native_dispatch_margins_archive_12_v2). Preselect six High and six Mathematician cases by UUID hash, re-audit the current hybrid plus guarded demand/hydro and same-hour nuclear. Evaluation only: solve seven conditional LPs per case (all 84 optimal and independently audited), pinning all binary values, bounding total direct CO2 and per-zone-hour unserved energy by the hybrid. Only aggregate outputs are exposed. Unfreezing all continuous controls saves EUR 1.856m median, lowering the pooled median gap vs 600-second archived feasible incumbents from 38.27 to 33.11 percent (High 19.07 to 16.05; Math 68.20 to 50.22); none within 5 percent. Relative to the full continuous adjustment, paired median opportunity lost if storage trajectories are fixed is EUR 1.218m, line flows fixed EUR 1.130m, reservoir hydro EUR 0.537m, demand deferral EUR 0.481m, and external market profile EUR 0.051m. The opportunity loss terms overlap: not additive; this is a conditional, small-subset diagnostic, not overall attribution. Fixing both storage, hydro and deferral leaves just EUR 6,832 median re-optimisation gains. The earlier preliminary run exhausted HiGHS cumulative per-model time budget on two plans; set per-arm time and complete both, retaining other proven rows. No LP data supplied to any candidate or model.

Direction of storage headroom, Dec 6 04:43 UTC (forensic_native_storage_direction_margin.py, native_storage_direction_margin_archive_8_v2). Eight disjoint deterministic-hash archive scenarios, four per family, all 48 offline restricted LPs optimal and audited, same frozen decisions and no worse hourly zonal ENS or direct emissions. Full continuous flexible savings EUR 1.975m median; incumbent gap pooled 15.48 to 9.75 percent, none within 5. Loss of headroom relative to full continuous: freeze charge EUR 0.820m median, freeze discharge EUR 1.061m, freeze both/storage EUR 1.253m, freeze interzone flows EUR 1.030m, freeze both storage and interzone EUR 1.677m. These values overlap; do not sum them or infer improvement by a heuristic. Same pattern on both four-case families. No solver decisions, labels, or prices carried over into training or prediction. Next test coherent cycles (both power directions, state trajectory, pooled hourly dispatch) grouped across assets in one subtree and against frozen-storage recalculation.

Whole storage-cycle proposals, Dec 6 04:46 UTC (benchmark_native_storage_cycle_group.py, native_storage_cycle_group_dev_871623). A proposal changes both charge and later discharge, matches exact retention/efficiency effects and terminal stock, then re-clears signed line flows and dispatch in both hours under the same aggregate direct fossil cap. Checked 180 positive/negative native-shaped cycle directions against the dynamic recurrence. On the same 24 development trees and 288 tree calls per arm (12 each), no storage edits saves EUR 49,873 and 5.39 t direct vs the starting plan. One-device cycles save EUR 90,068 and 18.26 t. Joint changes in one root branch save just EUR 8,259 and 0 t, with zero accepted multi-asset changes. One device vs no edit: seven cost wins, nine losses, eight ties, EUR 40,195 aggregate extra savings and EUR 0 paired median; direct CO2 lower on five and higher on one (12.87 t aggregate net decline), exact ENS unchanged. Warm stage incl menu and audit +216.9 ms median against no extra pass, paired -23.84 ms median/+78.54 ms p90 against no-cycle reclear (jitter and different feasible array path). Not promoted or distilled. Next optimize the identical proposal generator and check transfer or a narrower non-regression portfolio.

Compiled cycle menu and independent transfer, Dec 6 04:54 UTC (benchmark_native_storage_cycle_menu.py, native_storage_cycle_menu_dev_871623 and native_storage_cycle_menu_blind_871690). Stream interval SOC bounds and preserve original top-four order. Proposal identities and ordered menus match all 24 development and all 24 unseen 180--209-zone cases, with equal physical output metrics, accepted changes and counts. Paired warm stage including menu+audit drops 60.14 ms median on dev (20/24 faster, +14.44 ms p90), and 47.92 ms median on independent (19/24 faster, +19.90 ms p90); independent compiled arm takes 49.34 ms median against no extra pass, not an end-to-end speedup. At 288 calls per arm independent: cycles win only 3 vs re-clearing without edits, lose 13, tie 8, +EUR 9,116 total cost and +EUR 101 paired median; direct CO2 lower on 3, higher on 4, net -5.42 t; exact ENS and unchanged terminal SOC. The earlier net development benefit does not transfer. Keep the menu implementation as a faster exact control, not the cycle modifier as a default and no distillation.

Cover all hours without changing storage, Dec 6 04:56 UTC (benchmark_native_reclear_budget.py, native_reclear_budget_dev_871623). At 12 pooled two-hour calls per case (288 per arm), compare the earlier repeated battery-proxy hour menu to four orderings that each visit all 24 hours once. Simple consecutive pairs: eight cost wins, one loss, 15 ties, zero paired median and total EUR 34,992 extra savings; 2.65 t direct CO2 lower with two gains, none worse; exactly unchanged zonal-hourly ENS. Warm stage including menu and audit difference -3.45 ms median/+106.19 ms paired p90, no speed claim. Ranking pairs by fossil room, spill and market gives identical cost/emission metrics to sequential; spread order matches the early/late pairing with EUR 34,734 extra savings. Coverage matters more than priority in this dev test. Freeze simple consecutive pair as primary comparison, validate untouched variants on generated extreme seed 871691.

Whole-day post-plan re-clear, independent Dec 6 05:02 UTC (native_reclear_budget_blind_871691; unchanged benchmark_native_reclear_budget.py). On 24 unseen large extreme trees, preselected consecutive pairs cover all 24 hours once within the same 12 calls as the battery-derived hour menu. Against that control EUR 84,522 total savings, paired median EUR 150, 12 wins / 1 loss / 11 ties; direct CO2 -16.45 t net, two improvements and two regressions; exact zonal-hourly ENS unchanged, fixed storage. Warm stage minus control -3.32 ms paired median/+63.19 ms paired p90, no clear speed gain. Against no final pass, 14 wins with EUR 148,151 and 55.16 t direct saved, paired median EUR 279/0t, no cost or CO2 regressions, +63.33ms median (+132.48ms paired p90) including menu/audit. Physical rank ordering adds only EUR4,270 total over consecutive pairs on this cohort, same paired medians; did not preselect or promote based on this incidental difference. Covers all hours more effectively, but not a material step toward the cost gap target.

Whole-trajectory echo before neural proposal search, Dec 6 05:08 UTC (benchmark_native_trajectory_echo.py, native_trajectory_echo_dev_871623). Feed the final audited hybrid's on/off and thermal setpoints, storage rates, or both back into initial decoding, then repeat full proposal and physical chain. Neither arm retained any of 24 development outputs under stringent unchanged zonal-hourly ENS, direct CO2 and per-device terminal SOC gate. Before gating: thermal raw cost is higher EUR 424,552 median (7 lower out of 24), storage lower EUR 42,110 median (14 lower), joint lower EUR 41,549 median (13 lower). All storage/joint reruns differ from prior terminal stocks by only 3.00e-6 to 1.33e-5 MWh (med 6.50e-6): the prescribed 1e-6 gate rejects all, so the accepted null alone does not establish a quality regression. Additional warm end-to-audited run median +0.780s thermal/+1.105s storage/+0.849s joint. Next instrument guard components, distinguish harmless terminal rounding from true cost/CO2/zonal ENS tradeoffs, and localise how many simultaneous upstream edits are used.

Double-precision trajectory feedback on development trees, Dec 6 05:18 UTC (benchmark_native_trajectory_trust_precision.py, native_trajectory_trust_precision_dev_871623). A 35% power interpolation global or limited to one root subtree and a full subtree joint on/off+power feedback are compared on the same strong anchor, still requiring terminal SOC equality within 1e-6 MWh rather than relaxing numerical tolerance. The single-precision routes accepted zero; retaining settings in float64 removes the artificial threshold issue and can also change downstream tie/branch choices. Across 24 development trees, partial global 6 cost and CO2 wins EUR 1.309m/2742.40 t aggregate with +0.754/+1.324 s median/p90 warm; partial subtree 5 wins EUR 1.056m/3156.70 t +0.673/+1.261s; full joint subtree 6 wins EUR 1.388m/7168.25 t +0.536/+0.984s. No zonal-hourly ENS regressions; joint net ENS reduction only 0.00154 MWh. Paired quality medians zero, not promoted. Freeze joint subtree as primary and all mathematical rules before validating new generated extremes seed 871692, same anchor and no solver or labels.

Independent trajectory feedback, Dec 6 05:22 UTC (native_trajectory_trust_precision_blind_871692). Freeze primary full joint branch before new seed (24 unseen 179--209-zone extreme networks). Joint feedback gives five audited quality wins versus base and 19 exact fallback ties: EUR 1.120m and 1,628.65 t direct CO2 saved in aggregate; pair medians zero, terminal storage within 1e-6 and zonal-hourly ENS unchanged within tolerance. End-to-audited plan warm paired overhead +0.524 s median/+0.938 s p90. Fractional branch and grid each improve four cases, EUR 0.981m and 0.984m, about 1031–1034 t direct and 105.35 MWh ENS lower total; +0.617 and +0.618 s warm median overhead. Joint vs fractional branch wins/loses four each on cost and delivers less service improvement on two. Guarded benefits exist, not broad transfer and not a latency improvement. A cached exact raw neural seed replay is launched separately to isolate reload and network time; no distillation until comparison with strongest practical time/quality policy.

Exact neural seed reuse in the second pass, Dec 6 05:27 UTC (benchmark_native_trajectory_echo_cache.py, native_trajectory_echo_cache_dev_871623). Reuse original scenario data, immutable case structure and captured input arrays rather than loading and running the same initial neural dispatch twice. Interleaved same-machine end-to-audited plan, including first-pass capture cost and selection gate. All 24 candidate array digests identical even on rejected proposals; accepted decisions and all audited quality metrics exact. Paired warm e2e -113.63ms median/+83.53ms p90 (18 faster/6 slower). Second pass only -81.36ms/+23.46ms (20 faster); first pass +8.43ms median, jitter significant, not evidence that replay costs disappear. Exact repeat on the independent 871692 cohort now launched.

Independent exact seed reuse, Dec 6 05:32 UTC (native_trajectory_echo_cache_blind_871692, same 24 independent cases). Original and cached candidate arrays bit-identical in 24/24 (including rejected candidates), accepted decisions and quality unchanged. Warm same-machine from scenario load to audited final plan median reduction 98.35 ms, paired p90 reduction 8.44 ms, 22 faster/2 slower. Second-pass reduction 96.50 ms median and 8.00 ms p90. Reusing the raw inputs is an implementation gain, and does not make the second pass faster than no second pass. Next explore a conservative learned trigger with 72 new synthetic native training traces and a separate 24-case seed, comparing equal replay counts to fixed physical scores. That is a batch-budget evaluation of a trigger, not a fully learned planner; no LP/MILP data or outputs.

Learning the cached feedback trigger without solver labels, Dec 6 05:38 UTC (benchmark_native_trajectory_gate_traces.py, benchmark_native_trajectory_gate_train.py, native_trajectory_gate_v1). Train on 72 synthetic native cases from 871693--695 (11 accepted teacher replays), freeze an eight-hidden-unit classifier before loading test traces. Held-out 871696 has six audited replay wins worth EUR 1.252m, 3559.67 t direct CO2 and 26.90 MWh ENS total, no regressions via existing guard. Equal batch budgets of 6/24 and 12/24: physical branch trajectory-change magnitude captures EUR 530,395 and EUR 1,127,611 (42.4/90.1 percent of full); student EUR 51,410 and EUR 654,313 (4.1/52.3 percent), despite 5 of 6 wins selected at budget 12. Physical catches the high-value extreme benefit and most ENS benefit, student none. Exact programmed physical neuron reproduces the ranking; a fixed residual programmed into student does not change savings at either equal budget. Threshold calibration on dev has shifted replay counts (e.g. intended half selects 15 student vs 17 physical), not a matched comparison. Timings in this study are single warm-trace sums plus scoring, not a separately measured end-to-end rollout. Do not retain classifier; if pursuing learning, use value-aware ranking and fresh test cohort.

Value-aware learning for the replay trigger, Dec 6 05:43 UTC (benchmark_native_trajectory_gate_value.py and native_trajectory_gate_v1/gate_value, independent seed 871697). Use the same 72 solver-free development traces; weight pairwise ranking by log audited savings, with a robust absolute objective. Full joint replay yields three wins on the 24 held-out scenarios, saving EUR 1.055m and 3842.94 t direct CO2, no service change. At six calls the student selects two and earns EUR 468,874 (44.4%) and 1751.73 t versus zero for both fixed comparators. At 12 calls the student still earns EUR 468,874 while simple physical earns EUR 991,529 (93.9%) and 3237.62 t, with two wins per method. The unchanged programmed residual does not improve either equal-budget outcome. Estimates from one warm trace per case should not be read as true deployment time or promotion over the strongest rule. Independent seeds differ starkly at tight budget. Predeclare two fresh 24-case cohorts (871698, 871699) for alternating both rankings at equal budgets; rerun each ranking there without retraining.

Two untouched replay-ranking portfolios, Dec 6 05:50 UTC (native_trajectory_gate_v1/portfolio/summary.json). Freeze value learner, physical score and alternating deduplicated order before applying to two new 24-case extreme cohorts (871698--699); same 6 or 12 replays each and cached solver-free feedback. Full replay gives 4 and 2 wins (EUR 1.506m and EUR 222,886). At six calls on 871698, value student EUR 523,456 vs physical EUR 393,832 and mixture EUR 64,843; all zero on 871699. At 12 on 871698 the mixture yields three wins (EUR 917,288 saved and 3659.74 t direct CO2 lower with unchanged hourly zonal ENS); physical EUR 458,675, student EUR 523,456, service proxy EUR 982,839 with 33.06 MWh lower ENS but 1112.30 t CO2 saved. On 871699 at 12, mixture and service proxy save nothing; physical and student each select the same EUR 38,146 and 252.05 t win, unchanged ENS. No uniform dominance or promotion; no new fit and no independent end-to-end rollout measurement. Next test an exact early guard that bypasses late corrections when an already-worse zonal hourly ENS or terminal SOC will provably remain unchanged.

Invariant-based early rejection, Dec 6 06:00 UTC (benchmark_native_trajectory_tail_screen.py, native_trajectory_tail_screen_dev_871623). The post-replay tail preserves each zonal hourly shortfall and every storage unit's terminal stock, so a candidate already violating either acceptance guard cannot be rescued by it. In the full control verify exact before/after equality of these invariants. Across 24 development trees the shortcut skips 15 tails (all service, none stock), preserves all 24 output array digests, six accepted candidates, cost, direct CO2 and ENS exactly. Interleave three warm replicates per arm, discard first: paired end-to-audited plan median -105.67 ms and p90 +30.31 ms (20 faster, four slower); replay phase -110.15 ms and +71.93 ms. This is an implementation gain, not learning or a quality improvement over the base without replay. Frozen implementation now running on separate cohort 871692.

Validation of early rejection, Dec 6 06:10 UTC (native_trajectory_tail_screen_blind_871692). Same frozen rule on 24 extreme trees independent from its development data (previously used to characterize the replay policy). Fifteen tails skipped, all because of hourly zonal shortfall; all 24 output array digests, the five accepted replays and audited cost, direct CO2 and ENS exactly unchanged. Warm interleaved paired E2E median -107.91 ms, p90 +51.19 ms (17 faster, seven slower). Replay phase -107.03 ms median and +65.31 ms p90. Reproducible median gain but not a tail-latency guarantee or a substitute for the no-replay baseline. Next collect request-level distillation labels from 72 designated development scenarios with the solver-free replay teacher and no optimization data.

Distillation of raw hourly requests, Dec 6 06:20 UTC (benchmark_native_trajectory_student_traces.py and benchmark_native_trajectory_student.py). The audited arithmetic replay teacher admits 11 of 72 development scenarios, never using LP/MILP or their labels. Record signed request residuals for commitment, thermal power, battery and pumped storage; use no edit as the target when the teacher is rejected. Hold out 24 development scenarios for tuning (three accepted teacher replays); 48 for fitting (eight accepted). On development validation, support F1 0.3772 (precision 0.3537, recall 0.4040); magnitude MAE 0.07678 in normalized heterogeneous channels versus 0.05589 if no entries change. This is weak imitation, not evidence about audited plans. Next compare the frozen one-pass student, same student with fixed ReLU request bounds, deterministic same-branch raw-plan projection, unmodified hybrid, and screened two-pass arithmetic teacher. A separate raw-flow diagnostic verifies the signed subtree balance of both decoded plans, then measures conditional pressure from thermal/storage-only changes with remaining injections held fixed. This does not measure audited violations or establish causality.
