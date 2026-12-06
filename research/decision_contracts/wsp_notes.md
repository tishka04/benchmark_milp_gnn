# Weight-space programming for the dispatch network

We directly write the weight tensors. No fitting, simulation-driven tuning, gradient,
or LP/MILP is involved. The definition follows [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
and [WeightCode](https://arxiv.org/abs/2611.25476) in the narrow sense of programmable
weight construction, not a claim that the narrow test demonstrates open-ended LLM
weight editing.

- `wsp_compiled.py`: a fixed feature bank and hand-authored output coefficients generate
  hard commitment commands and continuous centered battery / demand response and flow
  controls. The original residual decoder initially implemented ramp and dispatch.
  The identical-computation literal implementation is the primary parity witness.
- `wsp_exact_thermal.py`: compiles the shutdown/ramp envelopes and chronological local
  merit rule to explicit affine/ReLU matrices using min(a,b)=a-ReLU(a-b). The
  joint powered-network path no longer calls the procedural thermal merit decoder.
  Commitment minimum-up-time latching, physically reachable storage/debt bounds,
  and reserve delivery accounting remain arithmetic physical decoding, not all
  weights. The matched literal control receives identical information and formulas.
- `wsp_deadline_compiled.py`: interleaves warm process timing on fresh profiles. A
  deterministic comparator first runs the literal WSP-equivalent heuristic, then
  proposes network merit and multicycle schedules, accepting only reductions in
  cost that preserve both service quantities. Compares every on-time pair, keeps
  deadline misses separate, and does not infer extra scenario counts from repetitions.

Reproduction from the repository root in PowerShell:
```powershell
$env:OPENBLAS_NUM_THREADS=1
python -m research.decision_contracts.wsp_compiled --out research/decision_contracts/results/wsp_multicycle.json --n 128 --repeat 3 --seeds 1271429 512743
python -m research.decision_contracts.wsp_exact_thermal --out research/decision_contracts/results/wsp_thermal.json
python -m research.decision_contracts.wsp_exact_thermal --out research/decision_contracts/results/wsp_thermal_3x24.json --zones 3 --hours 24 --n 64
python -m research.decision_contracts.wsp_deadline_compiled --out research/decision_contracts/results/wsp_deadline.json
```

All compared plans passed physical accounting. Positive shortage remains permitted
and is reported separately. At 2x8, entire-plan parity of the expanded WSP network
with directly programmed arithmetic held over two fresh 128-day cohorts with
max difference < 3.6e-14. At 3x24, it held over 128 configurations with max
difference < 2.9e-14. Short-run latency improvement reflects implementation, not
improved plan quality, is CPU-specific, and tail latency is not consistently improved.
The stronger multicycle rule has distinctly better cost and service when time allows.
A useful learning experiment would hold the compiled initial policy fixed and compare
two different ways of improving it, but that is a different question from no-learning WSP.

