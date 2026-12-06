"""Use bounded ramp-safe generation at already-online units as a last shutdown fallback."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as cover
from . import benchmark_native_shutdown_storage_bridge as fwd
from . import benchmark_native_shutdown_bridge_dr as flex
from .benchmark_native_shutdown_bridge_reach import run as bridge
from .benchmark_native_shutdown_dr_distill import trial
from .benchmark_native_coordinate import tb
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_decoder import T,U,TF,SL,Q,PQ,DB

EPS=fwd.EPS


@njit(cache=True)
def cover_with_online(x,f,st,par,rr,ix):
    added=0.
    credit=0.
    dt,voll=par[0],par[3]
    for k in range(x.shape[1]):
        for h in range(x.shape[2]):
            if x[SL,k,h]<=EPS:
                continue
            for index in ix[k]:
                if index<0 or x[SL,k,h]<=EPS:
                    break
                path=rr[index]
                j=int(path[0,0])
                if x[U,j,h]<.5:
                    continue
                _,upper=tb(x,st,j,h)
                dx=min(x[SL,k,h],upper-x[T,j,h],room_path(f,path,h))
                if dx<=EPS:
                    continue
                x[T,j,h]+=dx
                x[SL,k,h]=max(0.,x[SL,k,h]-dx)
                send_path(f,path,h,dx)
                credit+=dt*dx*(voll-st[j,TF])
                added+=dt*dx
    return credit,added


def attempt(c,z,action,rd,rb):
    k,a,b=action
    ok,x,f,g,need=fwd.direct_prefix(z[2],z[4],c.st,c.costs,*rd,k,a,b)
    if not ok:
        return z,0.,0.
    blocks=z[3]
    support=0.
    if need>fwd.EPS:
        x,f,h,_=fwd.bridge4(x,f,c.st,c.costs,*rb,True,x[SL]>fwd.EPS)
        if np.max(x[SL])>fwd.EPS:
            x,f,j,_=flex.recharge_later(x,f,c.st,c.costs,*rb)
            h+=j
        if np.max(x[SL])>fwd.EPS:
            x,f,blocks,j,_=flex.deferral(x,f,blocks,c.st,c.dyn,c.costs,c.block,c.dr_cost,*rb)
            h+=j
        if np.max(x[SL])>fwd.EPS:
            j,support=cover_with_online(x,f,c.st,c.costs,*rd)
            h+=j
        if np.max(x[SL])>fwd.EPS:
            return z,0.,0.
        g+=h-c.costs[3]*(need-x[SL].sum())*c.costs[0]
    # Fuel/carbon check before accepting. Fuel emissions factors are uniform
    # within each native instance, and the final independently audited metric
    # checks direct CO2 separately.
    if g<=EPS or x[T].sum()>z[2][T].sum()+1.e-7:
        return z,0.,0.
    x[SL]=z[2][SL]
    assert np.array_equal(x[[Q,PQ,DB],:,-1],z[2][[Q,PQ,DB],:,-1])
    return (z[0]-g,z[1],x,blocks,f,z[5]),float(g),float(support)


def run(c,q,enabled,cap=64):
    rd,rb=cover.prepare(c,14),cover.prepare(c,8)
    z=q
    checks=moves=used=0
    mwh=0.
    for k,a,b in fwd.menu(c,q):
        if checks>=cap:
            break
        if not np.all(z[2][U,k,a:b]>.5):
            continue
        if enabled:
            z,g,v=attempt(c,z,(k,a,b),rd,rb)
        else:
            z,g=trial(c,z,(k,a,b),rd,rb)
            v=0.
        checks+=1
        moves+=int(g>0.)
        used+=int(v>0.)
        mwh+=v
    return z,dict(checks=checks,moves=moves,reallocations=used,reallocated_mwh=mwh)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,q=cover.plan(net,recipes,rank,ck,r,"mixed")
            q,*_=cover.apply(c,q,"cover",128)
            q,_=bridge(c,q,4,64)
            model=d.build_uc_model(data)
            row=dict(r)
            ts={name:[] for name in ("control","reallocation")}
            for j in range(4):
                order=("control","reallocation") if (j+i)%2==0 else ("reallocation","control")
                for arm in order:
                    t=perf_counter()
                    z,stats=run(c,q,arm=="reallocation")
                    ts[arm].append(perf_counter()-t)
                    if j==0:
                        assert np.array_equal(z[2][SL],q[2][SL])
                        assert np.array_equal(z[2][[Q,PQ,DB],:,-1],q[2][[Q,PQ,DB],:,-1])
                        row[arm]=dict(d.metrics(c,z,0.),**stats,audit=d.audit_physical(data,z,model=model))
            for arm in ts:
                row[arm]["seconds"]=median(ts[arm][1:])
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1,row["reallocation"]["reallocations"],round(row["reallocation"]["eur"]-row["control"]["eur"]),flush=True)
    rep=dict(n=len(rows),reallocating_cases=sum(row["reallocation"]["reallocations"]>0 for row in rows),
             max_audit=max(row[k]["audit"] for row in rows for k in ("control","reallocation")))
    for k in ("eur","ens","direct_co2_t","seconds","checks","moves"):
        z=np.array([row["reallocation"][k]-row["control"][k] for row in rows])
        rep[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.9)),total=float(z.sum()),
                    lower=int((z< -1.e-6).sum()),higher=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()
