"""Solver-free native tree redistribution for ramp-compatible thermal CO2 cuts.

Hold thermal commitment, imports/exports, ENS, storage, hydro and DR fixed.
Move only renewable spill or disposed overgeneration into real thermal reductions.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from .benchmark_native_decoder import T,U,V,HQ,SL,WI,WW,SO,SW,O,TF,TM
from .benchmark_native_ramp_bundle import slack
from .benchmark_native_spill_tree import static,tree,graph_layer,get_models,build_uc_model
from .benchmark_native_spill_recut import sub
from .benchmark_native_storage import ROOT,metrics
from .benchmark_native_service import audit_physical


@njit(cache=True)
def thermal_cap(q, st):
    n,h=q[T].shape
    cap=np.empty((n,h))
    up=np.empty_like(cap)
    down=np.empty_like(cap)
    for k in range(n):
        for t in range(h):
            cap[k,t]=max(0.,q[T,k,t]-q[U,k,t]*st[k,TM])
            up[k,t],down[k,t]=slack(q,st,k,t)
        cap[k,0]=min(cap[k,0],down[k,0])
    return cap,up,down


@njit(cache=True)
def greatest_minorant(cap,up,down):
    """Greatest r<=cap with r[t]-r[t-1]<=down[t], and reverse <=up[t]."""
    r=cap.copy()
    for k in range(r.shape[0]):
        for t in range(1,r.shape[1]):
            r[k,t]=min(r[k,t],r[k,t-1]+down[k,t])
        for t in range(r.shape[1]-2,-1,-1):
            r[k,t]=min(r[k,t],r[k,t+1]+up[k,t+1])
    return r


@njit(cache=True)
def least_majorant(proposal,up,down):
    """Least r>=proposal with r[t]-r[t-1]<=down[t], and reverse <=up[t]."""
    r=proposal.copy()
    for k in range(r.shape[0]):
        for t in range(1,r.shape[1]):
            r[k,t]=max(r[k,t],r[k,t-1]-up[k,t])
        for t in range(r.shape[1]-2,-1,-1):
            r[k,t]=max(r[k,t],r[k,t+1]-down[k,t+1])
    return r


@njit(cache=True)
def interval_route(flow,source,demand,bfs,parent,line,sign,cap,materialize):
    """Positive subtree exchange means child exports to parent.

    With lossless lines, subtree feasible exchange is the sum of child
    intervals translated by [local supply 0..S] minus local demand.
    """
    base_lo=-demand.copy()
    lo=base_lo.copy()
    hi=source-demand
    for v in range(len(bfs)-1,-1,-1):
        k=bfs[v]
        for t in range(demand.shape[1]):
            if v==0:
                if lo[k,t]>1.e-7 or hi[k,t]<-1.e-7:
                    return False,np.empty_like(demand),np.empty_like(flow)
            else:
                x=sign[k]*flow[line[k],t]
                lo[k,t]=max(lo[k,t],-cap[k]-x)
                hi[k,t]=min(hi[k,t],cap[k]-x)
                if lo[k,t]>hi[k,t]+1.e-7:
                    return False,np.empty_like(demand),np.empty_like(flow)
                lo[parent[k],t]+=lo[k,t]
                hi[parent[k],t]+=hi[k,t]
                base_lo[parent[k],t]+=lo[k,t]
    if not materialize:
        return True,np.empty_like(demand),np.empty_like(flow)

    # Root exchange is pinned at zero. At each node fill local sources
    # then dispatch residual requests to its children in fixed BFS order.
    remaining=np.empty_like(demand)
    export=np.zeros_like(demand)
    used=np.zeros_like(demand)
    next_flow=flow.copy()
    for v in range(len(bfs)):
        k=bfs[v]
        for t in range(demand.shape[1]):
            if v>0:
                p=parent[k]
                a=max(0.,min(remaining[p,t],hi[k,t]-lo[k,t]))
                export[k,t]=lo[k,t]+a
                remaining[p,t]-=a
                next_flow[line[k],t]+=sign[k]*export[k,t]
            extra=max(0.,export[k,t]-base_lo[k,t])
            used[k,t]=min(source[k,t],extra)
            remaining[k,t]=max(0.,extra-used[k,t])
    if np.max(remaining)>2.e-6:
        return False,used,next_flow
    return True,used,next_flow


@njit(cache=True)
def source_caps(q):
    return np.maximum(0.,q[O])+np.maximum(0.,q[WW])+np.maximum(0.,q[SW])


@njit(cache=True)
def hourly_hint(q,f,source,upper,bfs,parent,line,sign,cap):
    # The unmodified recut circuit supplies a constructive hourwise
    # witness. Synthetic channels are only an encoding for tree routing.
    v=q.copy()
    v[O]=source
    v[WI]=upper
    v[SO]=0.
    graph_layer(v,f.copy(),bfs,parent,line,sign,cap,True)
    return np.maximum(0.,upper-v[WI])


@njit(cache=True)
def realization(q,f,st,costs,bfs,parent,line,sign,cap,mode,rounds):
    source=source_caps(q)
    upper,up,down=thermal_cap(q,st)
    room=greatest_minorant(upper,up,down) if mode==2 else upper
    hint=hourly_hint(q,f,source,room,bfs,parent,line,sign,cap)
    # The minorant is componentwise below an explicitly routable receipt
    # vector. Removing sink demands cannot make a lossless flow infeasible.
    cut=greatest_minorant(hint,up,down)
    alpha=1.
    if mode==1:
        target=least_majorant(hint,up,down)
        for k in range(cut.shape[0]):
            for t in range(cut.shape[1]):
                if target[k,t]>1.e-10:
                    alpha=min(alpha,upper[k,t]/target[k,t])
        alpha=max(0.,alpha)
        ok,_,_=interval_route(f,source,alpha*target,bfs,parent,line,sign,cap,False)
        if not ok:
            l,r=0.,alpha
            for _ in range(rounds):
                m=.5*(l+r)
                ok,_,_=interval_route(f,source,m*target,bfs,parent,line,sign,cap,False)
                if ok:
                    l=m
                else:
                    r=m
            alpha=l
        cut=alpha*target
    if np.max(cut-upper)>1.e-7:
        raise ValueError("Thermal headroom exceeded")
    if np.max(cut[:,1:]-cut[:,:-1]-down[:,1:])>1.e-7:
        raise ValueError("Thermal downward ramp exceeded")
    if np.max(cut[:,:-1]-cut[:,1:]-up[:,1:])>1.e-7:
        raise ValueError("Thermal upward ramp exceeded")
    ok,source_use,next_flow=interval_route(f,source,cut,bfs,parent,line,sign,cap,True)
    if not ok:
        raise ValueError("Carbon tree routing failed")
    g=0.
    for k in range(cut.shape[0]):
        for t in range(cut.shape[1]):
            s=source_use[k,t]
            o=min(s,q[O,k,t])
            w=min(max(0.,s-o),q[WW,k,t])
            v=min(max(0.,s-o-w),q[SW,k,t])
            q[O,k,t]-=o
            q[WW,k,t]-=w
            q[SW,k,t]-=v
            q[WI,k,t]+=w
            q[SO,k,t]+=v
            q[T,k,t]-=cut[k,t]
            g+=st[k,TF]*cut[k,t]+costs[6]*o+costs[4]*(w+v)
    f[:,:]=next_flow
    return costs[0]*g,costs[0]*cut.sum(),alpha,costs[0]*hint.sum()


def apply(c, base, topology, mode, routes=None, reroute=True, rounds=10):
    q,f=base[2].copy(),base[4].copy()
    if not (np.all(c.st[:,TF]>=0.) and c.costs[6]>=0. and c.costs[4]>=0.):
        raise ValueError("No cost-nonincreasing guarantee at these native prices")
    cz,dt=0.,float(c.costs[0])
    priced=c.costs[6]>c.costs[4]
    first=graph_layer(q,f,*topology,True) if reroute and priced else 0.
    mwh=0.;alpha=1.;hint=0.
    if mode in ("minorant","majorant","prescreen"):
        # Native model has one aggregate thermal unit per node.
        s,mwh,alpha,hint=realization(q,f,c.st,c.costs,*topology,2 if mode=="prescreen" else int(mode=="majorant"),rounds)
        cz=-s
    elif mode=="existing":
        if routes is None:
            raise ValueError("Need existing deterministic routes")
        score=(np.maximum(0.,q[T]-q[U]*c.st[:,TM,None])*c.st[:,TF,None]).ravel()
        order=np.argsort(-score,kind="stable")
        before=float(q[T].sum())
        cz,*_=sub(q,f,c.st,c.costs,*routes,order[score[order]>1.e-8],1)
        mwh=dt*(before-float(q[T].sum()))
    elif mode!="graph":
        raise ValueError(mode)
    last=graph_layer(q,f,*topology,True) if priced and mode!="graph" else 0.
    assert np.array_equal(q[[U,V,HQ,SL]],base[2][[U,V,HQ,SL]])
    assert np.max(q[T]-base[2][T])<1.e-7
    plan=(base[0]+cz-dt*(c.costs[6]-c.costs[4])*(first+last),base[1],q,base[3],f,base[5])
    return plan,dict(thermal_mwh=float(mwh),matched_mwh=float(hint),alpha=float(alpha))


def main():
    import logging
    import torch

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cohort",type=Path,required=True)
    p.add_argument("--limit",type=int)
    p.add_argument("--runs",type=int,default=5)
    a=p.parse_args()
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=get_models()
    paths=json.loads(a.cohort.read_bytes())["test"][:a.limit]
    names=("graph","existing","minorant","minorant_first","majorant","prescreen_first")
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for j,item in enumerate(paths):
        file=a.out/(item["scenario_id"]+".json")
        if file.exists():
            rows.append(json.loads(file.read_bytes()))
            continue
        d,c,b,rr,ix=static(net,recipes,item)
        t=tree(c.topology)
        model=build_uc_model(d)
        record=dict(item)
        for label in (names if j%2==0 else names[::-1]):
            times=[]
            for _ in range(a.runs+1):
                start=perf_counter()
                q,details=apply(c,b,t,("minorant" if label=="minorant_first" else "prescreen" if label=="prescreen_first" else label),
                                routes=(rr,ix),reroute=label not in ("minorant_first","prescreen_first"))
                times.append(perf_counter()-start)
            record[label]=dict(metrics(c,q,float(np.median(times[1:]))),
                               **details,audit=audit_physical(d,q,model=model))
        tmp=file.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(file)
        rows.append(record)
        print(j+1,record["minorant"]["thermal_mwh"],record["majorant"]["thermal_mwh"],flush=True)
    summary={}
    for b in ("graph","existing","minorant_first"):
        for n in names[1:]:
            if b==n:
                continue
            summary[n+"__"+b]={}
            for k in ("eur","direct_co2_t","ens","seconds"):
                values=np.array([r[n][k]-r[b][k] for r in rows])
                summary[n+"__"+b][k]=dict(med=float(np.median(values)),
                    p90=float(np.quantile(values,.9)),wins=int(np.sum(values< -1.e-7)))
    (a.out/"summary.json").write_text(json.dumps(dict(n=len(rows),differences=summary,
        max_audit=max(r[n]["audit"] for r in rows for n in names)),indent=2))
    print(summary,flush=True)


if __name__=="__main__":
    main()


