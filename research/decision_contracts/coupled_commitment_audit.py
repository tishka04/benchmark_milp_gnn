"""Exact binary schedule comparison, with conditional dispatch diagnostic."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .coupled_anticipatory_residual import prepare
from .coupled_pilot import scenarios
from .coupled_reference import solve_reference
from .coupled_residual_pilot import grid, metrics


def run(seed,n,sec,out):
    out.mkdir(parents=True,exist_ok=False)
    _,te=np.random.SeedSequence(seed).spawn(2)
    g=grid()
    rows=[]
    with (out/"days.jsonl").open("w",encoding="utf-8",buffering=1) as f:
        for x in scenarios(3,24,n,te,"test"):
            q=prepare(g,x)[2]
            r=solve_reference(g,x,sec)
            c=solve_reference(g,x,sec,fixed_on=q.on)
            if r.plan is None or c.plan is None or r.lower is None or c.lower is None:
                raise RuntimeError(f"No bounded solution for {x.id}")
            h=q.on.astype(bool); m=r.plan.on.astype(bool)
            start=lambda a:a & ~np.c_[np.zeros(a.shape[0],bool),a[:,:-1]]
            p=h[1::2]; t=m[1::2]
            both=p&t
            row=dict(id=x.id,all_match=float((h==m).mean()),peaker_match=float((p==t).mean()),
                slow_match=float((h[::2]==m[::2]).mean()),exact=bool(np.array_equal(h,m)),
                peaker_exact=bool(np.array_equal(p,t)),peaker_hours_rule=int(np.sum(p)),
                peaker_hours_milp=int(np.sum(t)),tp=int(np.sum(both)),fp=int(np.sum(p&~t)),
                fn=int(np.sum(~p&t)),tn=int(np.sum(~p&~t)),starts_rule=int(start(p).sum()),
                starts_milp=int(start(t).sum()),start_overlap=int((start(p)&start(t)).sum()),
                rule_cost=metrics(g,x,q)["cost"],full=r.upper,full_lb=r.lower,
                conditional=c.upper,conditional_lb=c.lower,max_gap=max(r.gap,c.gap))
            f.write(json.dumps(row)+"\n")
            rows.append(row)
            if len(rows) in (4,8,16,n):
                s={k:mean(r[k] for r in rows) for k in row if k not in ("id","exact","peaker_exact")}
                f1=2*s["tp"]/(2*s["tp"]+s["fp"]+s["fn"])
                payload=dict(n=len(rows),exact=sum(r["exact"] for r in rows),
                             peaker_exact=sum(r["peaker_exact"] for r in rows),f1=f1,**s)
                print(json.dumps(payload),flush=True)
                (out/"summary.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=2941)
    p.add_argument("--days",type=int,default=32)
    p.add_argument("--seconds",type=float,default=4.)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.seed,a.days,a.seconds,a.out)
