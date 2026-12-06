"""Paired timed comparison: trained complete policy vs programmed policy."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .coupled_full_distill import Network, case, features, physical
from .coupled_grid import validate, widths
from .coupled_pilot import scenarios
from .wsp_compiled import compile_weights
from .wsp_exact_thermal import programmed_plan, write_thermal

LIMITS=(.5,1.,1.5,2.,5.,12.)


def run(prior,out,seed,n,repeats):
    torch.set_num_threads(1)
    g=case();t=8
    test=scenarios(g.zones,t,n,np.random.SeedSequence(seed),"paired")
    head=compile_weights(g,t)
    thermal=write_thermal(g,t)
    ck=torch.load(prior/"model.pt",weights_only=False) # own checkpoint
    model=Network(len(ck["mu"]),*widths(g,test[0]))
    model.load_state_dict(ck["models"]["outcome"])
    model.eval()
    def learned(x):
        return model.plan(g,x,torch.from_numpy((features([x])[0]-ck["mu"])/ck["sd"]))
    def authored(x):
        return programmed_plan(g,x,head,thermal)
    methods=(learned,authored)
    for x in test[:5]:
        for f in methods:
            f(x)
    values=[]; times=[]
    for x in test:
        day=[]
        for i in range(repeats):
            block=[None,None]
            for j in (i%2,(i+1)%2):
                start=perf_counter_ns()
                q=methods[j](x)
                dt=(perf_counter_ns()-start)/1e6
                block[j]=dt
                if i==0:
                    if not validate(g,x,q):
                        raise RuntimeError("Physical constraints failed")
                    entry=physical(g,q)
                    if j==0:
                        l=entry
                    else:
                        a=entry
            day.append(block)
        values.append([l.tolist(),a.tolist()])
        times.append(day)
    tm,vs=np.asarray(times),np.asarray(values)
    d=vs[:,0]-vs[:,1]
    result=dict(seed=seed,n=n,times_ms=np.quantile(tm,[.5,.95],axis=(0,1)).T.tolist(),
                means=vs.mean(0).tolist(),budgets={},days=values)
    rng=np.random.default_rng(seed+197)
    for ms in LIMITS:
        ok=tm<=ms
        paired=np.any(np.all(ok,axis=2),axis=1)
        ds=d[paired]
        q=dict(completion=ok.mean((0,1)).tolist(),days=int(paired.sum()))
        if len(ds)>0:
            boots=ds[rng.integers(0,len(ds),(5000,len(ds)))].mean(1)
            q.update(delta=ds.mean(0).tolist(),ci=np.quantile(boots,[.025,.975],axis=0).T.tolist())
        result["budgets"][ms]=q
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="days"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run(a.prior,a.out,a.seed,80,7)

