"""Read paired storage test and optionally time independent cold processes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import numpy as np

OUT=Path("research/decision_contracts/results/native_storage_v1")
KEYS=("eur","eur_excl_ens","ens","direct_co2_t","direct_co2_t_per_mwh","gross_imports","gross_exports","cycle_mwh","seconds")

def dist(x):
    return dict(p50=float(np.quantile(x,.5)),p90=float(np.quantile(x,.9)),total=float(np.sum(x)))

def main():
    a=argparse.ArgumentParser()
    a.add_argument("phase",choices=("dev","test"))
    a.add_argument("--cold",type=int,default=0)
    args=a.parse_args()
    rows=json.loads((OUT/(args.phase+".json")).read_bytes())["rows"]
    arms=[k for k in ("control","fixed","switch") if k in rows[0]]
    out=dict(n=len(rows),arms={},deltas={})
    for arm in arms:
        active=rows[1:]
        out["arms"][arm]={k:dist([r[arm][k] for r in (active if k=="seconds" else rows)]) for k in KEYS if k in rows[0][arm]}
        if arm=="control": continue
        out["deltas"][arm]={k:dist([r[arm][k]-r["control"][k] for r in (active if k=="seconds" else rows)]) for k in KEYS if k in rows[0][arm]}
        out["deltas"][arm]["ens_wins"]=sum(r["control"]["ens"]-r[arm]["ens"]>1e-5 for r in rows)
        out["deltas"][arm]["ens_losses"]=sum(r[arm]["ens"]-r["control"]["ens"]>1e-5 for r in rows)
        out["deltas"][arm]["max_violation"]=max(r[arm]["audit"] for r in rows)
    refs=OUT/"refs30"
    incs={}
    for r in rows:
        f=refs/(r["scenario_id"]+".json")
        if f.exists():
            j=json.loads(f.read_bytes())
            if j.get("eur") is not None: incs[r["scenario_id"]]=j
    if len(incs)==len(rows):
        out["milp30"]={arm:dict(
            abs_gap=dist([r[arm]["eur"]-incs[r["scenario_id"]]["eur"] for r in rows]),
            pct_gap=dist([(r[arm]["eur"]-incs[r["scenario_id"]]["eur"]) / max(1e-9,abs(incs[r["scenario_id"]]["eur"])) * 100 for r in rows])
            ) for arm in arms}
    if args.cold:
        assert args.phase=="test"
        out["cold_seconds"]={"control":[],"variant":[]}
        for i in range(args.cold):
            for arm in (("control","variant") if i%2==0 else ("variant","control")):
                t=perf_counter()
                subprocess.run([sys.executable,"-m","research.decision_contracts.benchmark_native_storage","--phase","test","--cold",arm,"--index",str(i)], check=True,capture_output=True)
                out["cold_seconds"][arm].append(perf_counter()-t)
    dest=OUT/(args.phase+"_summary.json")
    if not args.cold and dest.exists():
        previous=json.loads(dest.read_bytes())
        if "cold_seconds" in previous: out["cold_seconds"]=previous["cold_seconds"]
    dest.write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2),flush=True)

if __name__=="__main__":main()


