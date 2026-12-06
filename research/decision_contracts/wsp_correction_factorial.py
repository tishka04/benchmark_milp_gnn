"""Factorial held-out ablation of learned binary vs continuous WSP corrections."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .coupled_full_distill import case, encode, features, physical
from .coupled_grid import decode, validate, widths
from .coupled_pilot import scenarios
from .wsp_compiled import compile_weights
from .wsp_exact_thermal import programmed_plan, write_thermal
from .wsp_learned_correction import Adapter


def run(seed,root,out,n):
    torch.set_num_threads(1)
    g=case();t=8
    test=scenarios(g.zones,t,n,np.random.SeedSequence(seed),"factorial")
    head=compile_weights(g,t);th=write_thermal(g,t)
    ck=torch.load(root/"model.pt",weights_only=False) # own checkpoint
    nb,nc=widths(g,test[0])
    adapt=Adapter(len(ck["mu"]),nb,nc)
    adapt.load_state_dict(ck["adapter"])
    adapt.eval()
    rows=[]
    for x in test:
        wsp=programmed_plan(g,x,head,th)
        b0,c0,_=encode(g,x,wsp)
        fx=(features([x])[0]-ck["mu"])/ck["sd"]
        inp=torch.from_numpy(np.r_[fx,2*b0-1,c0].astype(np.float32))
        with torch.no_grad():
            b1,c1=adapt(inp)
        bits=(b1.numpy()>=0).astype(int); ctrls=c1.numpy().astype(float)
        plans=[wsp,decode(g,x,bits,c0),decode(g,x,b0,ctrls),decode(g,x,bits,ctrls)]
        if not all(validate(g,x,q) for q in plans):
            raise AssertionError("Invalid physical schedule in ablation")
        a=np.array([physical(g,q) for q in plans])
        rows.append(a-a[0])
    y=np.array(rows)
    gap=y[:,3]-y[:,1]-y[:,2]
    rng=np.random.default_rng(seed+812)
    samples=rng.integers(0,n,(5000,n))
    result=dict(seed=seed,n=n,keys=["00","10","01","11"],metric_order=["cost","reserve_deficit","backup"],
                means=y.mean(0).tolist(),interaction=gap.mean(0).tolist(),
                ci95=np.quantile(gap[samples].mean(1),[.025,.975],axis=0).T.tolist(),
                days_joint_beats_both=int(((y[:,3,0]<np.min(y[:,1:3,0],axis=1)-1e-7)&
                                           (y[:,3,1:]<=np.min(y[:,1:3,1:],axis=1)+1.e-7).all(1)).sum()),
                rows=y.tolist())
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="rows"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--days",type=int,default=80)
    a=p.parse_args()
    run(a.seed,a.model,a.out,a.days)

