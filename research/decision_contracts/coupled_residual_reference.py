"""Offline benchmark only; never imported by the residual training pilot."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .coupled_pilot import scenarios
from .coupled_reference import solve_reference
from .coupled_residual_pilot import grid,metrics


def benchmark(config,out,seconds):
    c=json.loads(config.read_text(encoding="utf-8-sig"))
    g=grid(c["strong"])
    _,te=np.random.SeedSequence(c["seed"]).spawn(2)
    test=scenarios(3,24,c["test"],te,"test")
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    with (out/"days.jsonl").open("w",encoding="utf-8") as file:
        for x in test:
            r=solve_reference(g,x,seconds)
            if r.plan is None or r.lower is None:
                raise RuntimeError(f"No bounded reference for {x.id}")
            row=dict(id=x.id,upper=r.upper,lower=r.lower,gap=r.gap,status=r.status,**metrics(g,x,r.plan))
            rows.append(row)
            file.write(json.dumps(row)+"\n")
    summary=dict(seed=c["seed"],n=len(rows),max_gap=max(r["gap"] for r in rows),
                 means={k:mean(r[k] for r in rows) for k in rows[0] if k not in ("id","gap","status")})
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seconds",type=float,default=5.)
    a=p.parse_args()
    benchmark(a.pilot,a.out,a.seconds)
