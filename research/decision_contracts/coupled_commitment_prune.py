"""Service-preserving peaker pruning, no optimizer or reference labels."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .coupled_anticipatory_residual import prepare
from .coupled_grid import commitment, slices, validate
from .coupled_network_merit import dispatch_controls, reserve_controls
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid, metrics


def candidates(g,on):
    t=on.shape[1]
    for i,pl in enumerate(g.plants):
        if i%2==0:
            continue
        padded=np.r_[False,on[i].astype(bool),False]
        edges=np.flatnonzero(padded[1:]!=padded[:-1]).reshape(-1,2)
        for low,high in edges:
            for a,b in [(low,high)]+[(low,k) for k in range(low+1,high-pl.min_on+1)]+[(k,high) for k in range(low+pl.min_on,high)]:
                bits=on.copy()
                bits[i,a:b]=0
                settled=commitment(g,bits)
                if settled.sum()<on.sum() and np.array_equal(settled,bits):
                    yield bits


def prune(g,x,*,budget=12,passes=2):
    b,a,q=prepare(g,x)
    anchor=metrics(g,x,q)
    current=q
    ins=slices(g,x.T)
    effective=x.demand+q.charge-q.discharge-q.deferred+q.recovered
    cnt=0
    for _ in range(passes):
        best=current
        bestcost=metrics(g,x,current)["cost"]
        scored=[]
        for trial in candidates(g,current.on):
            removed=current.on-trial
            score=sum(float(np.dot(removed[i], 1.+(1.-current.p[i]/g.plants[i].capacity)*8))
                      for i in range(len(g.plants)))
            scored.append((score,trial))
        scored.sort(key=lambda t:-t[0])
        for _,trial in scored[:budget]:
            cnt+=1
            dispatch,_=dispatch_controls(g,replace(x,demand=effective),trial.ravel(),usable=.90)
            dispatch[ins[2]]=a[ins[2]]
            dispatch[ins[3]]=a[ins[3]]
            plan=reserve_controls(g,x,trial.ravel(),dispatch)
            m=metrics(g,x,plan)
            better=m["cost"]<bestcost-1e-8
            enough=(np.all(plan.reserve_shortfall<=q.reserve_shortfall+1e-7) and
                    np.all(plan.backup<=q.backup+1e-7))
            if better and enough:
                if not validate(g,x,plan):
                    raise RuntimeError("Bad pruning proposal")
                best=plan
                bestcost=m["cost"]
        if best is current:
            break
        current=best
    return q,current,cnt


def run(seed,n,out):
    out.mkdir(parents=True,exist_ok=False)
    g=grid()
    _,te=np.random.SeedSequence(seed).spawn(2)
    rows=[]
    for x in scenarios(3,24,n,te,"test"):
        a,b,count=prune(g,x)
        ma=metrics(g,x,a)
        mb=metrics(g,x,b)
        rows.append(dict(id=x.id,anchor=ma,pruned=mb,evaluated=count))
    result=dict(seed=seed,n=n,wins=sum(r["pruned"]["cost"]<r["anchor"]["cost"]-1e-7 for r in rows),
                arms={k:{m:mean(row[k][m] for row in rows) for m in rows[0][k]}
                      for k in ("anchor","pruned")})
    (out/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    (out/"days.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--days",type=int,default=32)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.seed,a.days,a.out)

