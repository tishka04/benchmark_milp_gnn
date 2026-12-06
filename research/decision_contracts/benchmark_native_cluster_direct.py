"""Check whether an upstream shutdown group has a cheaper exact residual implementation."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_cluster_commitment_signal import offer
from .benchmark_native_cluster_strong_guard import finish,verify
from .benchmark_native_joint_ramp_credit import route_targets
from .benchmark_native_decoder import T,U,V,TD,TS,TP,TU,TK
from .benchmark_native_signal_portfolio import guard


def direct(c,q,picks,drop_blocked):
    x=q[2]
    targets=np.zeros_like(x[T])
    selected=[]
    for z,a,e in picks:
        if np.max(x[T,z,a:e])<1.e-7:
            continue
        pin=c.st[z,TP] if a==0 else x[T,z,a-1]
        onprev=c.st[z,TU] if a==0 else x[U,z,a-1]
        ok=pin<=c.st[z,TD]*onprev+1.e-8 and (e==x.shape[2] or x[T,z,e]<=c.st[z,TS]*x[U,z,e]+1.e-8)
        if not ok:
            if drop_blocked:continue
            return q,0,0.
        targets[z,a:e]=x[T,z,a:e]
        selected.append((z,a,e))
    if not selected:
        return q,0,0.
    while selected:
        moved,f,g,_=route_targets(x,q[4],c.topology,c.st,c.costs,targets,False)
        if np.max(np.abs(x[T]-moved[T]-targets))<1.e-7:
            break
        if not drop_blocked:
            return q,0,0.
        bad=np.max(np.abs(x[T]-moved[T]-targets),axis=1)
        ix=max(range(len(selected)),key=lambda i:bad[selected[i][0]])
        z,a,e=selected.pop(ix)
        targets[z,a:e]=0.
    if not selected:
        return q,0,0.
    for z,a,e in selected:
        removed=x[V,z,a:e].sum()
        added=x[U,z,e]-x[V,z,e] if e<x.shape[2] else 0.
        g+=c.st[z,TK]*(removed-added)
        moved[U,z,a:e]=0.
        moved[V,z,a:e]=0.
        if e<x.shape[2]:
            moved[V,z,e]=moved[U,z,e]
    if g<=1.e-7:
        return q,0,0.
    w=(q[0]-g,q[1],moved,q[3],f,q[5])
    assert guard(c,q,w,True)
    return w,len(selected),float(targets.sum()*c.costs[0])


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
    arms=("direct","subset")
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            t=perf_counter()
            raw=b.d.base(net,r)
            data,c,p,y,_=raw
            q=finish(net,recipes,rank,ck,r,raw,None,b.PathCache())
            a=verify(data,q)
            row=dict(r,control=dict(b.d.metrics(c,q,perf_counter()-t),audit=a["max_physical_residual"]))
            times={m:[] for m in arms};out={}
            for rep in range(5):
                for m in (arms if (i+rep)%2==0 else arms[::-1]):
                    t=perf_counter()
                    picks,_=offer(c,p,"cluster")
                    n,k,v=direct(c,q,picks,m=="subset")
                    out[m]=(n,k,v,len(picks))
                    times[m].append(perf_counter()-t)
            for m,(w,k,v,picks) in out.items():
                a=verify(data,w)
                row[m]=dict(b.d.metrics(c,w,median(times[m][1:])),moves=int(k),mwh=v,picks=picks,
                            audit=a["max_physical_residual"])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(m,row[m]["picks"],row[m]["moves"],round(row[m]["eur"]-row["control"]["eur"])) for m in arms],flush=True)
    s=dict(n=len(rows),max_audit=max(r[m]["audit"] for r in rows for m in ("control",*arms)))
    for m in arms:
        rr=s[m]=dict(used=sum(r[m]["moves"]>0 for r in rows))
        for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            v=np.array([r[m][k]-r["control"][k] if k!="seconds" else r[m][k] for r in rows])
            rr[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                       lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(s,indent=2))
    print(s,flush=True)


if __name__=="__main__":
    main()