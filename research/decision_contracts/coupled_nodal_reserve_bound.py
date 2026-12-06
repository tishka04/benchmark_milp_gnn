"""Offline lower bound: full physically available reserve with the same energy plan."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

from .coupled_full_distill import case
from .coupled_domain_condition import profiles, holdouts, vec
from .coupled_nodal_stress import shear
from .coupled_compiled_baseline import parameters, proposals, trace
from .coupled_compiled_network import prep
from .coupled_nodal_decoder import forward
from .coupled_grid import Plan, reserve_headroom


def measure(g,x,q):
    caps=reserve_headroom(g,q.on,q.p).reshape(2,2,x.T).sum(1)
    gline=g.lines[0][2]
    raw=caps-g.reserve_fraction*x.demand
    d=np.maximum(0.,-raw)
    s=np.maximum(0.,raw)
    free=np.maximum(0.,gline-abs(q.flow[0]))
    best=d.sum()-np.minimum(free,np.minimum(d[0],s[1])+np.minimum(d[1],s[0])).sum()
    assert best>=-1e-8 and best<=q.reserve_shortfall.sum()+1e-7
    # Existing energy actions are fixed. Difference is room in reserve commands alone.
    return np.array([q.reserve_shortfall.sum(),max(best,0),q.reserve_shortfall.sum()-best])


def work(p):
    cfg=json.loads(Path(p).read_text(encoding="utf-8"))
    ck=torch.load(Path(p).with_suffix(".pt"),weights_only=False) # project-owned
    opts=proposals()
    known=case(); stress=holdouts(known)["stress_grid_front"][0]
    keys=np.random.SeedSequence(cfg["seed"]).generate_state(40)
    res={}
    for tag in cfg["test"]:
        w=tag.split("_")[1]
        g=stress if tag.startswith("stress") else known
        k=int(keys[{"normal":32,"front":33,"shear":34}[w]])
        xs=tuple(shear(k,cfg["ntest"])) if w=="shear" else profiles(k,cfg["ntest"],w)
        pp=parameters(g)
        out={"rule":[measure(g,x,trace(g,x,opts,pp)[-1][3][1]) for x in xs]}
        for name,state in ck["models"].items():
            (u,c),w,mu,sd=prep(g,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":state}))
            av=vec(g).astype(np.float64)
            out[name]=[measure(g,x,Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,name=="nodal"))) for x in xs]
        res[tag]={k:np.mean(v,axis=0).tolist() for k,v in out.items()}
    return res

if __name__=="__main__":
    print(json.dumps(work(sys.argv[1]),indent=2))

