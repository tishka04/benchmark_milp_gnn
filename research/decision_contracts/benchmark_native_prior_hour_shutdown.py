"""Verify one frozen candidate coupling a feasible neutral transfer to a shutdown."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_continue_shutdown import validate
from .benchmark_native_coordinate import tb
from .benchmark_native_decoder import T,U,V,SL,TF,TD,TR,TM,TP,TU
from .benchmark_native_nuclear_thermal_tree import apply_tree
from .benchmark_native_reinvest_service import base_plan,extend
from .benchmark_native_service_nuclear import route_nuclear
from .benchmark_native_shutdown_storage_bridge import direct_prefix
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_topology_cache import PathCache
from .screen_native_prior_hour_shutdown import screen


def trial(c,q,paths,action):
    k,a,b,j=map(int,action[:4])
    if k<0:
        return q,"no_candidate"
    h=a-1
    x,f=q[2].copy(),q[4].copy()
    dm=x[T,k,h]-c.st[k,TD]*x[U,k,h]
    assert dm>1e-8 and x[U,k,h]>.5 and x[U,j,h]>.5
    assert abs(c.st[k,TF]-c.st[j,TF])<1e-8
    rr,ix=paths
    p=next(rr[ri] for ri in ix[k] if ri>=0 and int(rr[ri,0,0])==j)
    _,hi=tb(x,c.st,j,h)
    assert min(hi-x[T,j,h],room_path(f,p,h))>=dm-1.e-8
    prev=c.st[k,TP] if h==0 else x[T,k,h-1]
    on=c.st[k,TU] if h==0 else x[U,k,h-1]
    floor=max(c.st[k,TM]*x[U,k,h],prev-c.st[k,TR]*x[U,k,h]
              -c.st[k,TD]*(on-x[U,k,h]+x[V,k,h]))
    assert x[T,k,h]-dm>=floor-1e-8
    x[T,k,h]-=dm
    x[T,j,h]+=dm
    send_path(f,p,h,dm)
    ok,x,f,g,missing=direct_prefix(x,f,c.st,c.costs,rr,ix,k,a,b)
    if not ok:
        return q,"boundary"
    if missing>1e-8:
        x,f,recovery,_=route_nuclear(x,f,c.topology,c.st,c.costs,False)
        if np.max(x[SL])>1e-8:
            return q,"uncovered"
        g+=recovery-c.costs[3]*missing*c.costs[0]
    x[SL]=q[2][SL]
    y=(q[0]-g,q[1],x,q[3],f,q[5])
    if not guard(c,q,y,True) or g<=1e-7:
        return q,"not_better"
    return y,"accepted"


def apply(c,q,paths):
    _,_,_,_,_,action=screen(q[2],q[4],c.st,c.topology,*paths)
    w,reason=trial(c,q,paths,action)
    return w,reason


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        memo=PathCache()
        data,c,q=base_plan(net,recipes,rank,ck,r,memo)
        q=extend(c,q,14,memo);paths=memo(c,14)
        model=d.build_uc_model(data)
        ctl,_,_=apply_tree(c,q,False)
        ts=[]
        for _ in range(5):
            t=perf_counter();w,reason=apply(c,q,paths);ts.append(perf_counter()-t)
        if w is not q:
            validate(data,c,w,model,0.)
        new,_,_=apply_tree(c,w,False)
        if not guard(c,ctl,new,True) or new[0]>=ctl[0]-1e-7:
            new=ctl
        row=dict(r,reason=reason,control=validate(data,c,ctl,model,0.),
                 joint=validate(data,c,new,model,float(np.median(ts[1:]))))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,reason,round(new[0]-ctl[0],2),flush=True)
    report=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("control","joint")))
    for k in ("eur","eur_excl_ens","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
        a=np.array([r["joint"][k]-r["control"][k] for r in rows])
        report[k]=dict(med=float(np.median(a)),p90=float(np.quantile(a,.9)),
                       lower=int((a< -1e-6).sum()),higher=int((a>1e-6).sum()),total=float(a.sum()))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
