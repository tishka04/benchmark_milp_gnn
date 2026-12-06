"""Read-only pairing against the hydro evaluation's HiGHS incumbents."""
import json
from pathlib import Path
from statistics import median
OUT=Path("research/decision_contracts/results/native_hydro_v1")
rows=json.loads((OUT/"test.json").read_bytes())["rows"]
refs={r["scenario_id"]:json.loads((OUT/"refs30"/(r["scenario_id"]+".json")).read_bytes()) for r in rows}
assert all("eur" in ref for ref in refs.values())
def s(x):return float(median(x))
arms=("control","same_water","drawdown")
report={}
for a in arms:
    rr=[(r[a],refs[r["scenario_id"]]) for r in rows]
    pct=[(p["eur"]-h["eur"])/abs(h["eur"])*100 for p,h in rr if abs(h["eur"])>1e-6]
    common=set(rr[0][0]["energy"])&set(rr[0][1]["energy"])
    report[a]=dict(pct_gap=s(pct),within_5=sum(p<=5 for p in pct),abs_gap=s([p["eur"]-h["eur"] for p,h in rr]),
        regret_lb=s([max(0.,p["eur"]-h["eur"]) for p,h in rr]),
        regret_ub=s([p["eur"]-h["lower_bound"] for p,h in rr if h["lower_bound"] is not None]),
        delta_ens=s([p["ens"]-h["ue"] for p,h in rr]),
        paired={k:s([p[k]-h[k] for p,h in rr]) for k in ("direct_co2_t","gross_imports","gross_exports","hydro_final_mwh")},
        paired_mwh={k:s([p["energy"][k]-h["energy"][k] for p,h in rr]) for k in sorted(common)})
report["reference"]=dict(n=len(refs),optimal=sum(h["termination"]=="optimal" for h in refs.values()),
    ens=s([h["ue"] for h in refs.values()]),direct_co2_t=s([h["direct_co2_t"] for h in refs.values()]))
(OUT/"paired_refs.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
print(json.dumps(report,indent=2))
