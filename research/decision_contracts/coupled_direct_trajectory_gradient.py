"""Mechanistic challenger: one exact sensitivity step, no trained weights."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .coupled_direct_trajectory import (KEYS, Policy, evaluate, expected, features,
                                        states, tensor_score)
from .coupled_direct_trajectory_audit import guarded, prepared
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid
from .coupled_reserve_headroom import stress_profiles, transfer_grid


def direction(g,b,extra):
    zero=torch.zeros((*b["demand"].shape,2),requires_grad=True)
    s,h=states(g,b,zero)
    costs=tensor_score(g,b,s,h)
    val=costs@costs.new_tensor([1.,extra[0],extra[1]])
    grad,=torch.autograd.grad(val.sum(),zero)
    return -grad/grad.abs().amax(dim=(1,2),keepdim=True).clamp(min=1.)


def candidate(g,b,d,step):
    with torch.no_grad():
        s,h=states(g,b,(d*step).clamp(-1.,1.))
    return evaluate(g,b,s.numpy(),h.numpy())


def compare(seed,out,nval,ntest,modeldir):
    torch.set_num_threads(2)
    ck=torch.load(modeldir/"model.pt",weights_only=True)
    option=tuple(ck["option"])
    model=Policy()
    model.load_state_dict(ck["state_dict"])
    _,va,te,ts=np.random.SeedSequence(seed).spawn(4)
    g=grid()
    v=prepared(g,scenarios(3,24,nval,va,"val"),option)
    a=expected(g,v)
    results=[]
    for extra in ((0.,0.),(100.,150.)):
        d=direction(g,v,extra)
        for step in (.10,.25,.5,1.):
            r=guarded(a,candidate(g,v,d,step))
            results.append((r[:,0].mean(),extra,step))
    _,extra,step=min(results)

    def report(g,x):
        b=prepared(g,x,option)
        anchor=expected(g,b)
        mid=perf_counter()
        analytic=guarded(anchor,candidate(g,b,direction(g,b,extra),step))
        t_h=perf_counter()-mid
        mid=perf_counter()
        with torch.no_grad():
            s,h=states(g,b,model(features(g,b)))
        ml=guarded(anchor,evaluate(g,b,s.numpy(),h.numpy()))
        t_l=perf_counter()-mid
        d=ml-analytic
        rng=np.random.default_rng(seed+114)
        boots=d[rng.integers(0,len(anchor),(5000,len(anchor)))].mean(1)
        return dict(n=len(anchor),means={name:dict(zip(KEYS,rows.mean(0).tolist()))
                         for name,rows in [("anchor",anchor),("gradient",analytic),("network",ml)]},
                    delta=dict(zip(KEYS,d.mean(0).tolist())),
                    ci95=dict(zip(KEYS,np.quantile(boots,[.025,.975],axis=0).T.tolist())),
                    counts=[int((z[:,0]<anchor[:,0]-.01).sum()) for z in (analytic,ml)],
                    candidate_seconds=[t_h,t_l],paired_delta=d.tolist())
    tg=transfer_grid(5)
    result=dict(seed=seed,shared=option,extra=extra,step=step,
                test=report(g,scenarios(3,24,ntest,te,"test")),
                transfer=report(tg,stress_profiles(tg,ntest,ts)))
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:({i:j for i,j in v.items() if i!="paired_delta"}
                         if k in ("test","transfer") else v) for k,v in result.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--dir",type=Path,required=True)
    p.add_argument("--val",type=int,default=32)
    p.add_argument("--test",type=int,default=64)
    a=p.parse_args()
    compare(a.seed,a.dir/"gradient_control.json",a.val,a.test,a.dir)

