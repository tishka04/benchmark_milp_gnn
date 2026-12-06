"""Offline MILP bounds on the exact held-out scenarios used by the coupled pilot."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .coupled_grid import active_limits,grid_case
from .coupled_pilot import scenarios
from .coupled_reference import solve_reference


def run(pilot,out,limit):
    config=json.loads(pilot.read_text())
    out.mkdir(parents=True,exist_ok=False)
    regimes=sorted({(x["zones"],x["hours"],x["strong"]) for x in config["runs"]})
    summaries=[]
    with (out/"bounds.jsonl").open("w",encoding="utf-8") as file:
        for nz,t,strong in regimes:
            g=grid_case(nz,strong)
            _,te=np.random.SeedSequence(config["seed"]+nz).spawn(2)
            profiles=scenarios(nz,t,config["test_n"],te,"test")
            rows=[]
            for p in profiles:
                r=solve_reference(g,p,limit)
                row=dict(id=p.id,zones=nz,hours=t,strong=strong,upper=r.upper,lower=r.lower,gap=r.gap,status=r.status,
                         active=active_limits(g,r.plan) if r.plan is not None else None)
                rows.append(row)
                file.write(json.dumps(row)+"\n")
            full=all(x["upper"] is not None and x["lower"] is not None for x in rows)
            summary=dict(zones=nz,hours=t,strong=strong,n=len(rows),
                         bounded=sum(x["upper"] is not None and x["lower"] is not None for x in rows),
                         within_001=sum(x["gap"] is not None and x["gap"]<=.0001+1e-8 for x in rows),
                         mean_lower=mean(r["lower"] for r in rows) if full else None,
                         mean_upper=mean(r["upper"] for r in rows) if full else None)
            for k in ("ramp","line","dr_recovery","reserve_shared_capacity","reserve_shortfall"):
                a=[r["active"][k] for r in rows if r["active"] is not None]
                summary[k]=mean(a) if a else None
            summaries.append(summary)
            print(json.dumps(summary),flush=True)
    (out/"summary.json").write_text(json.dumps(summaries,indent=2),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seconds",type=float,default=5.)
    a=p.parse_args()
    run(a.pilot,a.out,a.seconds)


if __name__=="__main__":
    main()

