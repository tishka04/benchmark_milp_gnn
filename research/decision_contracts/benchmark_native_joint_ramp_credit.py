"""Project joint thermal reductions onto 24-hour ramps, then reroute exactly."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_anchor_carbon_swap import root_trial
from .benchmark_native_anchor_tree_credit import route_credit
from .benchmark_native_decoder import T,U,O,WW,SW,WI,SO,TC,TF,TR,TM,TP,TU
from .benchmark_native_signal_portfolio import guard


@njit(cache=True)
def route_targets(x0,f0,topo,st,par,targets,programmed):
    x,f=x0.copy(),f0.copy()
    n,nt=x[T].shape
    dt=par[0]
    gain,credit=0.,0.
    local_supply=np.zeros(n);local_sink=np.zeros(n)
    supply=np.zeros(n);sink=np.zeros(n)
    export=np.zeros(n);take=np.zeros(n)
    to_sell=np.zeros(n);to_buy=np.zeros(n)
    for h in range(nt):
        for k in range(n):
            local_supply[k]=max(0.,x[O,k,h])+max(0.,x[WW,k,h])+max(0.,x[SW,k,h])
            local_sink[k]=max(0.,targets[k,h])
        supply[:]=local_supply
        sink[:]=local_sink
        for i in range(n-1):
            k,p,l,sg,cap=topo[i];k,p,l=int(k),int(p),int(l)
            flow=sg*f[l,h]
            lo=-max(0.,cap+flow);hi=max(0.,cap-flow)
            e=supply[k]-sink[k]
            export[k]=lo+max(0.,e-lo)-max(0.,e-hi) if programmed else min(hi,max(lo,e))
            supply[p]+=max(0.,export[k])
            sink[p]+=max(0.,-export[k])
        for i in range(n-1,-1,-1):
            k,p,l,sg,_=topo[i];k,p,l=int(k),int(p),int(l)
            if p<0:
                take[k]=0.
            else:
                up=min(to_sell[p],max(0.,export[k]))
                dn=min(to_buy[p],max(0.,-export[k]))
                to_sell[p]-=up;to_buy[p]-=dn
                take[k]=up-dn
                f[l,h]+=sg*take[k]
            unused=min(supply[k],max(0.,sink[k]+take[k]))
            replace=max(0.,unused-take[k])
            src=min(unused,local_supply[k]);dest=min(replace,local_sink[k])
            x[T,k,h]-=dest
            for si,pi in ((O,-1),(WW,WI),(SW,SO)):
                used=min(src,x[si,k,h]);src-=used
                x[si,k,h]-=used
                if pi>=0:x[pi,k,h]+=used
                gain+=dt*used*(par[6] if si==O else par[4])
            gain+=dt*dest*st[k,TF]
            credit+=dest
            to_sell[k]=max(0.,unused-min(unused,local_supply[k]))
            to_buy[k]=max(0.,replace-dest)
    return x,f,gain,credit


@njit(cache=True)
def lower_ramp_projection(original,raw,on,st):
    floor=raw.copy()
    n,nh=floor.shape
    for z in range(n):
        r=st[z,TR]
        if on[z,0]>.5 and st[z,TU]>.5:
            floor[z,0]=max(floor[z,0],st[z,TP]-r)
        for h in range(1,nh):
            if on[z,h]>.5 and on[z,h-1]>.5:
                floor[z,h]=max(floor[z,h],floor[z,h-1]-r)
        for h in range(nh-2,-1,-1):
            if on[z,h]>.5 and on[z,h+1]>.5:
                floor[z,h]=max(floor[z,h],floor[z,h+1]-r)
    return np.minimum(original,floor)


def joint(c,q,programmed):
    x,f=q[2],q[4]
    root=int(c.topology[-1,0])
    target=np.maximum(0.,x[T]-c.st[:,TM,None]*x[U])
    target[root]=0.
    raw,ff,gg,raw_credit=route_targets(x,f,c.topology,c.st,c.costs,target,programmed)
    if raw_credit<1.e-8:
        return x,f,0.,0.,0.
    projected=lower_ramp_projection(x[T],raw[T],x[U],c.st)
    if np.max(np.abs(projected-raw[T]))<=1.e-9:
        return raw,ff,gg,raw_credit,raw_credit
    target=np.maximum(0.,x[T]-projected)
    y,v,g,credit=route_targets(x,f,c.topology,c.st,c.costs,target,programmed)
    assert np.max(np.abs(y[T]-projected))<1.e-7
    return y,v,g,credit,raw_credit


def run(c,q,arm):
    if arm=="chronological":
        x,f,g,credit=route_credit(q[2],q[4],c.topology,c.st,c.costs)
        optimistic=credit
    else:
        x,f,g,credit,optimistic=joint(c,q,arm=="fixed_relu")
    base=(q[0]-g,q[1],x,q[3],f,q[5])
    root=int(c.topology[-1,0])
    x,m,j,k=root_trial(x,q[5],c.st,c.costs,root,.9*credit,arm=="fixed_relu")
    final=(q[0]-g-j,q[1],x,q[3],f,m)
    assert guard(c,q,base,True) and guard(c,q,final,True)
    return base,final,credit,optimistic,k


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    arms=("chronological","joint","fixed_relu")
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            memo=b.PathCache()
            data,c,q=b.base_plan(net,recipes,rank,ck,r,memo)
            q=b.extend(c,q,14,memo)
            t,_,_=b.apply_tree(c,q,False)
            q,_,_=b.policy(c,q,memo(c,14),memo(c,4),"bridge",t)
            model=b.d.build_uc_model(data)
            row=dict(r,control=b.validate(data,c,q,model,0.))
            times={m:[] for m in arms};plans={}
            for rep in range(5):
                for m in (arms if (i+rep)%2==0 else arms[::-1]):
                    t0=perf_counter();plans[m]=run(c,q,m);times[m].append(perf_counter()-t0)
            for x,y in zip(plans["joint"][1][2:],plans["fixed_relu"][1][2:]):
                assert np.allclose(x,y,atol=1.e-8,rtol=0.)
            for label,(n,w,credit,optimistic,k) in plans.items():
                row[label]=dict(b.validate(data,c,w,model,median(times[label][1:])),
                                credit_only=b.validate(data,c,n,model,0.),
                                credit=float(credit),raw=float(optimistic),on_hours=int(k))
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(m,round(row[m]["credit"]),round(row[m]["eur"]-row["control"]["eur"])) for m in arms],flush=True)
    summ=dict(n=len(rows),max_audit=max(r[m]["audit"] for r in rows for m in ("control",*arms)))
    for m,b0 in (("joint","chronological"),("joint","control"),("fixed_relu","joint")):
        rr=summ[m+"__"+b0]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            v=np.array([r[m][k]-r[b0][k] for r in rows])
            rr[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                       lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)


if __name__=="__main__":
    main()