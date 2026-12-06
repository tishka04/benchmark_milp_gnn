"""Anticipate market reachability in the raw hydro channel before decoding."""
from argparse import ArgumentParser
from contextlib import contextmanager
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_continue_shutdown import validate
from .benchmark_native_decoder import H,HQ,HC,HE
from .benchmark_native_nuclear_thermal_tree import apply_tree
from .benchmark_native_prior_hour_bridge_safe import policy
from .benchmark_native_reinvest_service import base_plan,extend
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_topology_cache import PathCache


@njit(cache=True)
def reach(topoflow,topo,market,marketcap):
    n,nt=topoflow.shape[0]+1,topoflow.shape[1]
    result=np.zeros((n,nt))
    for k in range(n-1,-1,-1):
        a,b,l,sg,cap=topo[k];a,b,l=int(a),int(b),int(l)
        for h in range(nt):
            if b<0:
                result[a,h]=max(0.,marketcap-market[1,h])+market[0,h]
            else:
                result[a,h]=min(result[b,h],max(0.,cap-sg*topoflow[l,h]))
    return result


@njit(cache=True)
def change(st,hydro,stock,reachable):
    n,nt=hydro.shape
    shift=np.zeros((n,nt))
    pairs=0.
    for j in range(n):
        cap,e=st[j,HC],st[j,HE]
        if cap<=.05 or e<=.05:
            continue
        for a in range(nt-1):
            # Leave enough reservoir/output slack at both ends. The corridor
            # screen here is per zone, not a simultaneous multi-zone guarantee.
            skip=max(0.,hydro[j,a]-reachable[j,a])
            if skip<=.05:
                continue
            b0=-1
            best=0.
            for b in range(a+1,min(nt,a+7)):
                spare=min(max(0.,cap-hydro[j,b]-shift[j,b]),reachable[j,b])
                if spare>best:
                    best=spare;b0=b
            if b0<0:
                continue
            volume=min(skip,best,.35*cap)
            for h in range(a,b0):
                volume=min(volume,max(0.,e-stock[j,h]))
            if volume<=.05:
                continue
            shift[j,a]-=volume
            shift[j,b0]+=volume
            pairs+=1.
    return shift,pairs


@contextmanager
def perturb(enabled):
    base=d.base
    count=[0.]
    if enabled:
        def with_shift(net,row):
            data,c,b,y,tr=base(net,row)
            rr=reach(b[4],c.topology,b[5],c.costs[12])
            move,n=change(c.st,b[2][H],b[2][HQ],rr)
            count[0]=n
            if n>0.:
                y=y.copy()
                y[:,:,5]+=move/np.maximum(c.st[:,HC,None],1e-8)
                b=d.dispatch(c,y)
            return data,c,b,y,tr
        d.base=with_shift
    try:
        yield count
    finally:
        d.base=base


def run(net,recipes,rank,ck,r,enabled):
    with perturb(enabled) as n:
        memo=PathCache()
        data,c,q=base_plan(net,recipes,rank,ck,r,memo)
        q=extend(c,q,14,memo)
        z,_,_=apply_tree(c,q,False)
        z,_,_=policy(c,q,memo(c,14),memo(c,4),"bridge",z)
        return data,c,z,n[0]


def main():
    parser=ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        times=[[],[]]
        outcomes={}
        for rep in range(3):
            for a in ((0,1) if (i+rep)%2==0 else (1,0)):
                t=perf_counter();outcomes[a]=run(net,recipes,rank,ck,r,bool(a));times[a].append(perf_counter()-t)
        data,c,base,_=outcomes[0]
        _,_,cand,n=outcomes[1]
        m=d.build_uc_model(data)
        accepted=guard(c,base,cand,True) and cand[0]<base[0]-1.e-7
        mb=validate(data,c,base,m,float(np.median(times[0][1:])))
        mc=validate(data,c,cand,m,float(np.median(times[1][1:])))
        row=dict(r,attempts=n,accept=bool(accepted),base=mb,candidate=mc)
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,int(n),accepted,round(mc["eur"]-mb["eur"]),flush=True)
    summary=dict(n=len(rows),with_signal=sum(r["attempts"]>0 for r in rows),
                 accepted=sum(r["accept"] for r in rows))
    for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
        delta=np.array([r["candidate"][k]-r["base"][k] for r in rows])
        kept=np.array([v if r["accept"] else 0. for v,r in zip(delta,rows,strict=True)])
        summary[k]=dict(med=float(np.median(delta)),guarded_med=float(np.median(kept)),
                        guarded_total=float(kept.sum()),lower=int(sum(delta<-1e-6)),higher=int(sum(delta>1e-6)))
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__=="__main__":
    main()
