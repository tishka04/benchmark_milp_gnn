"""Timing/quality for the new complete forecasters against a staged deterministic rule."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .coupled_full_distill import Network, case, choose_neighbour, features, physical, teacher
from .coupled_grid import decode, slices, validate, widths
from .coupled_network_merit import dispatch_controls, reserve_controls
from .coupled_pilot import scenarios
from .coupled_residual_pilot import reference_commands

MS=(.5,1.,1.5,2.,3.,5.,8.,12.,30.,50.)
TOL=1e-7


def deterministic(g,x):
    time=perf_counter_ns()
    stages=[]
    def on_time(q):
        stages.append(((perf_counter_ns()-time)/1.e6,q))
    bits=reference_commands(g,x)
    ctrl=np.full(widths(g,x)[1],.5)
    ctrl[slices(g,x.T)[1]]=1.
    chosen=decode(g,x,bits,ctrl,residual=True)
    on_time(chosen)
    base=physical(g,chosen)
    def take(q,m=None):
        nonlocal base,chosen
        if m is None:
            m=physical(g,q)
        if m[0]<base[0]-TOL and (m[1:]<=base[1:]+TOL).all():
            chosen,base=q,m
        on_time(chosen)
    a,_=dispatch_controls(g,x,bits,usable=.9)
    take(decode(g,x,bits,a,residual=True))
    take(reserve_controls(g,x,bits,a))
    q,m=teacher(g,x)
    take(q,m)
    take(*choose_neighbour(g,x,q,m))
    return stages


def trial(g,x,models,mu,sd,repeat):
    records=[]
    routines=[("rule",lambda:deterministic(g,x))]
    def predict(net):
        t=perf_counter_ns()
        f=torch.from_numpy((features([x])[0]-mu)/sd)
        q=net.plan(g,x,f)
        return [((perf_counter_ns()-t)/1.e6,q)]
    routines.extend((name,lambda p=p:predict(p)) for name,p in models.items())
    for i in range(repeat):
        result={}
        for j in range(len(routines)):
            name,build=routines[(i+j)%len(routines)]
            stages=build()
            if i==0 and not all(validate(g,x,q) for _,q in stages):
                raise AssertionError("Invalid generated plan")
            result[name]=[(t,physical(g,q).tolist()) for t,q in stages]
        records.append(result)
    return records


def stats(rows,keys):
    timings={}
    result={}
    for name in keys:
        total=np.array([[e[0] for e in p[name]] for r in rows for p in r])
        timings[name]=np.quantile(total,[.5,.95],axis=0).T.tolist()
    for name in keys[1:]:
        data={}
        for ms in MS:
            both=[]
            outcome=[]
            finish=np.zeros(2,dtype=int)
            for rec in rows:
                game=[]
                for p in rec:
                    chosen=[q for t,q in p["rule"] if t<=ms]
                    nn=[q for t,q in p[name] if t<=ms]
                    finish+=[int(bool(chosen)),int(bool(nn))]
                    if chosen and nn:
                        game.append(np.asarray(nn[0])-chosen[-1])
                if game:
                    both.append(len(game))
                    outcome.append(np.mean(game,0))
            count=sum(len(r) for r in rows)
            paired=np.array(outcome)
            obj=dict(rule_completion=finish[0]/count,net_completion=finish[1]/count,
                     paired_trials=sum(both),paired_days=len(both))
            if len(paired):
                rng=np.random.default_rng(len(rows)+91)
                bs=paired[rng.integers(0,len(paired),(5000,len(paired)))].mean(1)
                obj.update(mean=paired.mean(0).tolist(),
                           cb95=np.quantile(bs,[.025,.975],axis=0).T.tolist(),
                           net_dominance_share=float(((paired[:,0]<-TOL)&
                                                      (paired[:,1:]<=TOL).all(1)).mean()))
            data[ms]=obj
        result[name]=data
    return dict(timing_ms=timings,comparisons=result)


def run(modelroot,out,seed,n,repeats):
    torch.set_num_threads(1)
    g=case()
    xs=scenarios(2,8,n,np.random.SeedSequence(seed),"timed")
    ck=torch.load(modelroot/"model.pt",weights_only=False) # own checkpoint
    models={}
    dims=widths(g,xs[0])
    for name,f in ck["models"].items():
        model=Network(len(ck["mu"]),*dims)
        model.load_state_dict(f)
        model.eval()
        models[name]=model
    for x in xs[:4]:
        trial(g,x,models,ck["mu"],ck["sd"],2)
    raw=[trial(g,x,models,ck["mu"],ck["sd"],repeats) for x in xs]
    result=dict(seed=seed,n=n,repeats=repeats,**stats(raw,("rule",*models)),days=raw)
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="days"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--days",type=int,default=64)
    a=p.parse_args()
    run(a.prior,a.out,a.seed,a.days,a.repeats)

