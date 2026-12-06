"""Diagnostic arithmetic dispatch baseline. No solver and no fit to test cases."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .coupled_grid import decode, line_imports, operating_cost, slices, validate
from .coupled_pilot import run


def track_residual(g,x,bits,a):
    """Keep the original commitment, storage, demand response and energy flows.

    Dispatch one unit per zone towards residual load, hour by hour, subject to
    its ramp and the same shutdown-reachability envelope as the actual decoder.
    This is a comparator, not a learned replacement for the quantities.
    """
    if sorted(u.zone for u in g.plants)!=list(range(g.zones)):
        raise ValueError("This comparator requires exactly one plant per zone")
    q=decode(g,x,bits,a)
    sl=slices(g,x.T)
    ctl=a.copy()
    ctl[sl[1]]=1.
    therm=ctl[sl[0]].reshape(len(g.plants),x.T)
    target=x.demand-x.renewable-q.deferred+q.recovered+q.charge-q.discharge-line_imports(g,q.flow,x.T)
    for i,pl in enumerate(g.plants):
        upper=np.empty(x.T)
        next_off=None
        for h in range(x.T-1,-1,-1):
            if not q.on[i,h]:
                next_off=h
                upper[h]=0.
            else:
                upper[h]=pl.capacity if next_off is None else min(pl.capacity,(next_off-h)*pl.down)
        prev=0.
        for h in range(x.T):
            lo=max(0.,prev-pl.down)
            hi=max(lo,min(upper[h],prev+pl.up))
            v=float(np.clip(target[pl.zone,h],lo,hi))
            therm[i,h]=(v-lo)/(hi-lo) if hi>lo else 0.
            prev=v
    alt=decode(g,x,bits,ctl)
    if not validate(g,x,alt) or not np.array_equal(q.on,alt.on) or not np.array_equal(q.flow,alt.flow):
        raise RuntimeError("Probe violated original commitment or energy flows")
    return q,alt


def probe(config,out,selected):
    cfg=json.loads(config.read_text(encoding="utf-8-sig"))
    out.mkdir(parents=True,exist_ok=False)
    reports=[]
    with (out/"days.jsonl").open("w",encoding="utf-8") as file:
        def observe(g,test,z,p,mode,nz,t,strong,i):
            rows=[]
            for x in test:
                q,alt=track_residual(g,x,*p.action(p.embedding(z[x.id])))
                row=dict(profile=x.id,strong=strong,start=i,mode=mode,policy=operating_cost(g,q),
                         tracker=operating_cost(g,alt),backup=float(q.backup.sum()),
                         tracker_backup=float(alt.backup.sum()),policy_reserve_shortfall=float(q.reserve_shortfall.sum()),
                         tracker_reserve_shortfall=float(alt.reserve_shortfall.sum()))
                rows.append(row)
                file.write(json.dumps(row)+"\n")
            old=next(r for r in cfg["runs"] if r["strong"]==strong and r["start"]==i)["arms"][mode]["cost"]
            if abs(mean(r["policy"] for r in rows)-old)>1e-6:
                raise RuntimeError(f"Replay mismatch: {old}")
            ks=("policy","tracker","backup","tracker_backup","policy_reserve_shortfall","tracker_reserve_shortfall")
            summary=dict(strong=strong,start=i,mode=mode,days=len(rows),**{k:mean(r[k] for r in rows) for k in ks},
                         wins=sum(r["tracker"]<r["policy"] for r in rows))
            reports.append(summary)
            file.flush()
            print(json.dumps(summary),flush=True)
        run(out/"replay",train_n=cfg["train_n"],test_n=cfg["test_n"],starts=cfg["starts"],
            epochs=cfg["epochs"],seed=cfg["seed"],matched=cfg["matched"],big_only=True,
            observe=observe,only_modes={selected})
    (out/"summary.json").write_text(json.dumps(reports,indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("mixed","frozen"),default="mixed")
    a=p.parse_args()
    probe(a.pilot,a.out,a.mode)
