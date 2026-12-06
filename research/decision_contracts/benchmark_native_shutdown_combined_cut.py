"""Compare existing and cut-screened shutdown queues after preserving the same strong plan."""
import argparse
import logging
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
from .benchmark_native_shutdown_online_backup import run,d,cover,bridge,SL,Q,PQ,DB

from numba import njit
from .benchmark_native_shutdown_online_backup import attempt, tb, fwd
from .benchmark_native_decoder import T,U,V,TF,TK,TD,TS,TP,TU,O

@njit(cache=True)
def headrooms(x,st):
    v=np.zeros_like(x[T])
    for k in range(v.shape[0]):
        for h in range(v.shape[1]):
            if x[U,k,h]>.5:
                _,hi=tb(x,st,k,h)
                v[k,h]=max(0.,hi-x[T,k,h])
    return v


def widened_menu(c,q):
    x,f=q[2],q[4]
    clean=cover.renewable_cover(x,f,c.topology)
    head=headrooms(x,c.st)
    augmented=x.copy()
    augmented[O]+=head
    # Exact cut for one sink with fixed snapshots; subtract its own local
    # headroom, which cannot support its own outage. The trial, not the
    # cut, checks changing ramp and flow constraints across the window.
    combined=cover.renewable_cover(augmented,f,c.topology)-head
    coverage=np.minimum(x[T],clean)
    mask=(x[U]>.5)&(combined+1.e-7>=x[T])
    rec=[]
    nt=x.shape[2]
    for k in np.flatnonzero(mask.any(axis=1)):
        s=c.st[k]
        feas=mask[k]
        for a in np.flatnonzero(feas):
            prev=s[TP] if a==0 else x[T,k,a-1]
            on=s[TU] if a==0 else x[U,k,a-1]
            if prev>s[TD]*on+1.e-8:
                continue
            total=clean_mwh=starts=0.
            for b in range(a+1,nt+1):
                h=b-1
                if not feas[h]:
                    break
                total+=x[T,k,h]
                clean_mwh+=coverage[k,h]
                starts+=x[V,k,h]
                if b<nt and x[T,k,b]>s[TS]*x[U,k,b]+1.e-8:
                    continue
                if total<.05 or clean_mwh<.20*total:
                    continue
                restart=0. if b==nt else x[U,k,b]-x[V,k,b]
                score=clean_mwh*c.costs[0]*s[TF]+s[TK]*(starts-restart)
                if score>0.:
                    rec.append((-score,k,int(a),b))
    return [(k,a,b) for _,k,a,b in sorted(rec)]


def continuation(c,q,enabled,cap=16):
    if not enabled:
        return run(c,q,True,cap)
    rd,rb=cover.prepare(c,14),cover.prepare(c,8)
    z=q
    checks=moves=used=0
    mwh=0.
    cand=widened_menu(c,q)
    for k,a,b in cand:
        if checks>=cap:
            break
        if not np.all(z[2][U,k,a:b]>.5):
            continue
        z,g,v=attempt(c,z,(k,a,b),rd,rb)
        checks+=1
        moves+=int(g>0.)
        used+=int(v>0.)
        mwh+=v
    return z,dict(checks=checks,moves=moves,reallocations=used,reallocated_mwh=mwh,menu=len(cand))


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
            q,_=bridge(c,q,8,64)
            q,_=run(c,q,True,16)
            model=d.build_uc_model(data)
            row=dict(r,baseline=dict(d.metrics(c,q,0.),audit=d.audit_physical(data,q,model=model)))
            ts={name:[] for name in ("control","reallocation")}
            for j in range(4):
                order=("control","reallocation") if (j+i)%2==0 else ("reallocation","control")
                for arm in order:
                    t=perf_counter()
                    z,stats=continuation(c,q,arm=="reallocation",16)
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
    for arm in ("control","reallocation"):
        rep[arm+"_vs_preserved_base"]={}
        for k in ("eur","ens","direct_co2_t"):
            z=np.array([row[arm][k]-row["baseline"][k] for row in rows])
            rep[arm+"_vs_preserved_base"][k]=dict(med=float(np.median(z)),total=float(z.sum()),lower=int(sum(z< -1.e-6)),higher=int(sum(z>1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()
