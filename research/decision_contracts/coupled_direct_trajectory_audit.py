"""Two-plan matched deterministic replay for the direct trajectory pilot."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .coupled_anticipatory import cycle_states
from .coupled_direct_trajectory import (KEYS, Policy, evaluate, expected, features,
                                        pack, states)
from .coupled_multicycle import spread_inventory
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid
from .coupled_reserve_headroom import stress_profiles, transfer_grid

OPTIONS=((1,4,1.),(1,12,1.),(2,8,1.),(4,8,1.),(8,8,1.),(4,8,.75),(4,16,1.))


def guarded(a,b):
    accept=(b[:,0]<a[:,0]-1e-5)&np.all(b[:,1:]<=a[:,1:]+1e-7,axis=1)
    return np.where(accept[:,None],b,a)


def trajectory(g,b,option):
    nb,nd,w=option
    ss=[]; dd=[]
    for i,x in enumerate(b["x"]):
        # Reproduce the common baseline's prices in double precision.
        prices=b["prices64"][i]
        s,h=cycle_states(g,x,prices,1.,1.)
        for z in range(g.zones):
            if nb>1 or w<1.:
                s[z]=spread_inventory(prices[z],x.start_soc[z],g.battery_energy,
                                    np.full(x.T,g.battery_power*g.eta),
                                    np.full(x.T,g.battery_power/g.eta),
                                    nb,True,eta=g.eta,strength=w)
            if nd>1 or w<1.:
                h[z]=spread_inventory(-prices[z],0.,g.dr_backlog,
                                    np.minimum(g.dr_cap,.3*x.demand[z]),
                                    np.full(x.T,g.dr_recovery),
                                    nd,False,hurdle=g.dr_price,strength=w)
        ss.append(s); dd.append(h)
    return np.array(ss),np.array(dd)


def prepared(g,x,option):
    from .coupled_anticipatory import neutral
    x=list(x)
    contexts=[neutral(g,q) for q in x]
    b=pack(g,x,option,contexts)
    b["prices64"]=[u[3] for u in contexts]
    return b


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
    alt=min((q for q in OPTIONS if q!=option),
            key=lambda q:guarded(a,evaluate(g,v,*trajectory(g,v,q)))[:,0].mean())

    def report(g,x):
        start=perf_counter()
        b=prepared(g,x,option)
        anchor=expected(g,b)
        shared=perf_counter()-start
        mid=perf_counter()
        heur=guarded(anchor,evaluate(g,b,*trajectory(g,b,alt)))
        t_h=perf_counter()-mid
        mid=perf_counter()
        with torch.no_grad():
            s,h=states(g,b,model(features(g,b)))
        raw=evaluate(g,b,s.numpy(),h.numpy())
        ml=guarded(anchor,raw)
        t_l=perf_counter()-mid
        d=ml-heur
        rng=np.random.default_rng(seed+114)
        boots=d[rng.integers(0,len(anchor),(5000,len(anchor)))].mean(1)
        return dict(n=len(anchor),means={name:dict(zip(KEYS,rows.mean(0).tolist()))
                         for name,rows in [("anchor",anchor),("heuristic",heur),("unfiltered_network",raw),("network",ml)]},
                    delta=dict(zip(KEYS,d.mean(0).tolist())),
                    ci95=dict(zip(KEYS,np.quantile(boots,[.025,.975],axis=0).T.tolist())),
                    counts=[int((z[:,0]<anchor[:,0]-.01).sum()) for z in (heur,ml)],
                    candidate_seconds=[t_h,t_l],shared_seconds=shared,
                    paired_delta=d.tolist())
    tg=transfer_grid(5)
    result=dict(seed=seed,shared=option,deterministic_candidate=alt,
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
    compare(a.seed,a.dir/"matched.json",a.val,a.test,a.dir)

