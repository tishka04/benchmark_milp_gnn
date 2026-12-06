"""Offline factorial audit of the full-forecast arithmetic benchmark."""
import argparse
from itertools import combinations
from math import factorial
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .coupled_anticipatory_residual import prepare
from .coupled_pilot import scenarios
from .coupled_reference import solve_reference
from .coupled_residual_pilot import grid, metrics

GROUPS=("commitment","battery","demand_response","exchanges")


def summarize(rows, n):
    masks=sorted({r["mask"] for r in rows})
    need={m for m in masks if sum(r["mask"]==m for r in rows)==n}
    v={m:mean(r["upper"] for r in rows if r["mask"]==m) for m in need}
    answer=dict(days=n,rows=len(rows),bounds={str(m):
                [mean(r["lower"] for r in rows if r["mask"]==m),v[m]] for m in sorted(v)})
    if {0,15}<=need:
        baseline=mean(r["anchor"] for r in rows if r["mask"]==15)
        answer.update(anchor=baseline,local_reoptimization=baseline-v[0],
                      total=baseline-v[15],
                      one_at_a_time={name:v[0]-v[1<<i] for i,name in enumerate(GROUPS) if 1<<i in need})
    if len(need)==16:
        contributions={}
        for i,k in enumerate(GROUPS):
            bit=1<<i
            contributions[k]=sum(factorial(s.bit_count())*factorial(3-s.bit_count())/24*
                (v[s]-v[s|bit]) for s in range(16) if not s&bit)
        answer["shapley"]=contributions
    answer["max_relative_solver_gap"]=max(r["gap"] for r in rows)
    return answer


def run(seed,n,seconds,out):
    out.mkdir(parents=True,exist_ok=True)
    file=out/"days.jsonl"
    rows=[json.loads(s) for s in file.read_text(encoding="utf-8").splitlines() if s] if file.exists() else []
    if any((r["seed"],r["n"])!=(seed,n) for r in rows):
        raise ValueError("Resume requires identical seed and sample size")
    existing={(r["mask"],r["id"]) for r in rows}
    g=grid()
    _,te=np.random.SeedSequence(seed).spawn(2)
    xs=scenarios(3,24,n,te,"test")
    prepared={x.id:prepare(g,x)[2] for x in xs}
    with file.open("a",encoding="utf-8",buffering=1) as f:
        # First save the two extremes and all singleton relaxations; then
        # run the full factorial so the marginal gains can be averaged.
        for mask in (0,15,1,2,4,8,3,5,6,9,10,12,7,11,13,14):
            for x in xs:
                if (mask,x.id) in existing:
                    continue
                q=prepared[x.id]
                fixes={}
                if not mask&1: fixes["fixed_on"]=q.on
                if not mask&2: fixes["fixed_soc"]=q.soc
                if not mask&4: fixes["fixed_debt"]=q.debt
                if not mask&8: fixes.update(fixed_flow=q.flow,fixed_reserve_flow=q.reserve_flow)
                a=metrics(g,x,q)["cost"]
                r=solve_reference(g,x,seconds,**fixes)
                if r.plan is None or r.lower is None or r.upper is None or r.gap is None:
                    raise RuntimeError(f"No bounded solution: {x.id} mask={mask}")
                if a<r.lower-1e-4:
                    raise RuntimeError("The fixed-arithmetic plan should be feasible in every mask")
                row=dict(seed=seed,n=n,mask=mask,id=x.id,anchor=a,upper=r.upper,lower=r.lower,gap=r.gap,
                         performance=metrics(g,x,r.plan))
                f.write(json.dumps(row)+"\n")
                rows.append(row)
            result=summarize(rows,n)
            tmp=out/"summary.tmp"
            tmp.write_text(json.dumps(result,indent=2),encoding="utf-8")
            tmp.replace(out/"summary.json")
            print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=2941)
    p.add_argument("--days",type=int,default=32)
    p.add_argument("--seconds",type=float,default=5.)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.seed,a.days,a.seconds,a.out)
