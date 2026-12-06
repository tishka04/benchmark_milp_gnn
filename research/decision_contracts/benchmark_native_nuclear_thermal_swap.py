"""Same-hour substitution of fossil output with nuclear headroom on final audited plans."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_continue_shutdown import validate
from .benchmark_native_coordinate import nb,tb
from .benchmark_native_decoder import T,TF,TC,N,NK,NC
from .benchmark_native_reinvest_service import base_plan,extend
from .benchmark_native_topology_cache import PathCache


def order_routes(st,rr,ix):
    target=np.full(len(rr),-1,dtype=np.int64)
    k,j=np.where(ix>=0)
    target[ix[k,j]]=k
    assert np.all(target>=0)
    source=rr[:,0,0].astype(np.int64)
    gains=st[target,TF]-st[source,NK]
    indices=np.flatnonzero((gains>1e-8)&(st[source,NC]>0.)&(st[target,TC]>0.))
    return target,indices[np.argsort(-gains[indices],kind="stable")]


@njit(cache=True)
def move(x0,f0,st,dt,rr,target,order):
    x,f=x0.copy(),f0.copy()
    nz,nt=x[T].shape
    down=np.empty(nz)
    up=np.empty(nz)
    saved,shifted,n=0.,0.,0
    for t in range(nt):
        for k in range(nz):
            lo,_=tb(x,st,k,t)
            _,hi=nb(x,st,k,t)
            down[k]=max(0.,x[T,k,t]-lo)
            up[k]=max(0.,hi-x[N,k,t])
        for a in order:
            path=rr[a]
            j,k=int(path[0,0]),target[a]
            xfer=min(up[j],down[k])
            if xfer<.05:
                continue
            xfer=min(xfer,room_path(f,path,t))
            if xfer<.05:
                continue
            x[N,j,t]+=xfer
            x[T,k,t]-=xfer
            up[j]-=xfer
            down[k]-=xfer
            send_path(f,path,t,xfer)
            saved+=dt*xfer*(st[k,TF]-st[j,NK])
            shifted+=dt*xfer
            n+=1
    return x,f,saved,shifted,n


def apply(c,q,paths):
    rr,ix=paths
    target,order=order_routes(c.st,rr,ix)
    x,f,g,v,n=move(q[2],q[4],c.st,c.costs[0],rr,target,order)
    return (q[0]-g,q[1],x,q[3],f,q[5]),v,n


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
    arms=(2,14)
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        memo=PathCache()
        data,c,q=base_plan(net,recipes,rank,ck,r,memo)
        q=extend(c,q,14,memo)
        model=d.build_uc_model(data)
        row=dict(r,control=validate(data,c,q,model,0.0))
        paths={depth:memo(c,depth) for depth in arms}
        order=arms if i%2==0 else arms[::-1]
        times={a:[] for a in arms}
        plans={}
        for rep in range(5):
            for depth in (order if rep%2==0 else order[::-1]):
                t=perf_counter();plans[depth]=apply(c,q,paths[depth]);times[depth].append(perf_counter()-t)
        for depth,(p,v,n) in plans.items():
            assert p[0]<=q[0]+1e-7
            assert np.allclose(p[2][[T,N]].sum(axis=(0,1)),q[2][[T,N]].sum(axis=(0,1)),atol=1e-7,rtol=0.)
            mask=~np.isin(np.arange(len(p[2])),(T,N))
            assert np.array_equal(p[2][mask],q[2][mask])
            assert np.all(p[2][T]<=q[2][T]+1e-8) and np.all(p[2][N]>=q[2][N]-1e-8)
            assert p[3] is q[3] and p[5] is q[5]
            row[f"d{depth}"]=dict(validate(data,c,p,model,float(np.median(times[depth][1:]))),
                                  shifts=n,shift_mwh=v)
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(a,row[f"d{a}"]["shifts"],round(row[f"d{a}"]["eur"]-row["control"]["eur"])) for a in arms],flush=True)
    report=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("control","d2","d14")))
    for a,b in (("d2","control"),("d14","control"),("d14","d2")):
        m=report[a+"__"+b]={}
        for k in ("eur","eur_excl_ens","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            v=np.array([r[a][k]-r[b][k] for r in rows])
            m[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
