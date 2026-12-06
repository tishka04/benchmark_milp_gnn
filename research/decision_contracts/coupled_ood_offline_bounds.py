"""Offline economic headroom on a prespecified subset; never used in training."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from .coupled_full_distill import case
from .coupled_ood_compiled_both import predict_profiles
from .coupled_compiled_baseline import trace, proposals, parameters
from .coupled_reference import solve_reference
from .coupled_pilot import scenarios

def run(seed,out,n,limit):
    g=case()
    changed=replace(g,plants=tuple(replace(p,capacity=p.capacity*(.93 if i%2==0 else .96),up=p.up*.82,down=p.down*.92)
                                   for i,p in enumerate(g.plants)),lines=((0,1,g.lines[0][2]*.75),),reserve_fraction=.125)
    opt=proposals()
    results={}
    for i,regime in enumerate(("within","front","reconfigured")):
        gg=changed if regime=="reconfigured" else g
        pp=parameters(gg); ss=seed+i*8137
        xs=scenarios(2,8,80,np.random.SeedSequence(ss),"within") if regime=="within" else tuple(predict_profiles(ss,80,regime))
        rows=[]
        for x in xs[:n]:
            r=solve_reference(gg,x,limit)
            rr=trace(gg,x,opt,pp)[-1][1]
            rows.append(dict(id=x.id,upper=r.upper,lower=r.lower,gap=r.gap,rule=rr.tolist()))
        have=[x for x in rows if x["upper"] is not None and x["lower"] is not None]
        item=dict(n=len(rows),n_bounded=len(have),rows=rows)
        if have:
            l=np.mean([x["lower"] for x in have]);u=np.mean([x["upper"] for x in have])
            p=np.mean([x["rule"] for x in have],axis=0)
            item.update(lower=l,upper=u,rule_means=p.tolist(),
                        cost_gap=[float(p[0,0]/u-1),float(p[0,0]/l-1)])
        print(regime,json.dumps({k:v for k,v in item.items() if k!="rows"}),flush=True)
        results[regime]=item
    out.write_text(json.dumps(results,indent=2),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--n",type=int,default=10)
    p.add_argument("--seconds",type=float,default=1.)
    a=p.parse_args()
    run(a.seed,a.out,a.n,a.seconds)

