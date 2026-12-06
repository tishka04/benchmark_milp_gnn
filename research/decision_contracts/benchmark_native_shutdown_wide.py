"""Separate unused shutdown candidates from the transaction-budget limit."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_storage_bridge as fwd
from .benchmark_native_shutdown_dr_distill import trial
from .benchmark_native_decoder import T,U,V,TF,TK,TD,TS,TP,TU,SL

ARMS={"existing32":(.35,32),"wide32":(.70,32),"existing64":(.35,64),"wide64":(.70,64)}

def menu(c,q,missing_ratio):
    if missing_ratio==.35:
        return fwd.menu(c,q)
    x=q[2]
    reach=s.renewable_cover(x,q[4],c.topology)
    ranges=set()
    for k in range(len(c.st)):
        u=x[U,k]>.5
        lows=np.flatnonzero(u & ~np.r_[False,u[:-1]])
        highs=np.flatnonzero(u & ~np.r_[u[1:],False])+1
        for a,b in zip(lows,highs):
            ranges.add((k,a,b))
            for h in range(a,b):
                for w in (1,3,6):
                    if h+w<=b:
                        ranges.add((k,h,h+w))
    ranked=[]
    for k,a,b in ranges:
        old=c.st[k,TP] if a==0 else x[T,k,a-1]
        on=c.st[k,TU] if a==0 else x[U,k,a-1]
        if old>c.st[k,TD]*on+fwd.EPS:
            continue
        if b<x.shape[2] and x[T,k,b]>c.st[k,TS]*x[U,k,b]+fwd.EPS:
            continue
        p=x[T,k,a:b]
        total=p.sum()
        if total<.05:
            continue
        missing=float(np.maximum(0.,p-reach[k,a:b]).sum())
        if missing>missing_ratio*total:
            continue
        if a==0 and reach[k,0]+fwd.EPS<x[T,k,0]:
            continue
        startup=c.st[k,TK]*(x[V,k,a:b].sum()-(0 if b==x.shape[2] else x[U,k,b]-x[V,k,b]))
        ranked.append((-(c.st[k,TF]*total+startup)*(1-missing/total),k,a,b))
    return [(k,a,b) for _,k,a,b in sorted(ranked)]

def run(c,q,ratio,cap):
    rd,rb=s.prepare(c,14),s.prepare(c,4)
    proposals=menu(c,q,ratio)
    z=q;checks=0;moves=0
    for k,a,b in proposals:
        if checks>=cap:
            break
        if not np.all(z[2][U,k,a:b]>.5):
            continue
        z,g=trial(c,z,(k,a,b),rd,rb)
        checks+=1
        moves+=int(g>0.)
    return z,dict(checks=checks,moves=moves,menu=len(proposals))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    order=list(ARMS)
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=s.plan(net,recipes,rank,ck,r,"mixed");q,*_=s.apply(c,q,"cover",128)
        builder=d.build_uc_model(data)
        rec=dict(r)
        k=i%len(order)
        for arm in order[k:]+order[:k]:
            ts=[]
            for _ in range(4):
                t=perf_counter();z,n=run(c,q,*ARMS[arm]);ts.append(perf_counter()-t)
            assert np.array_equal(z[2][SL],q[2][SL]) and n["checks"]<=ARMS[arm][1]
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),**n,audit=d.audit_physical(data,z,model=builder))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,[(a,rec[a]["checks"],round(rec[a]["eur"]-rec["existing32"]["eur"])) for a in order],flush=True)
    rep=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in order))
    for a,b in (("wide32","existing32"),("existing64","existing32"),("wide64","existing64"),("wide64","wide32")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","checks","menu"):
            z=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                  wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
