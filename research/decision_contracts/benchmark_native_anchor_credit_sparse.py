"""Screen repeated carbon substitution to hours with a changed ramp neighbourhood."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_anchor_carbon_swap import root_trial
from .benchmark_native_anchor_tree_credit import route_credit
from .benchmark_native_root_fossil_export import envelope
from .benchmark_native_decoder import T,TF
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_coordinate import tb
from .benchmark_native_decoder import O,WW,SW,WI,SO,TC,TF
from numba import njit
from .benchmark_native_anchor_credit_repass import repass


def uprate(x,m,st,par,z,budget):
    # For equal market prices, avoided imports and additional exports have the same value.
    u=m.copy()
    u[1]-=u[0];u[0]=0.
    cap=envelope(x,u,st,par,z,False)
    add=cap-x[T,z]
    vol=float(add.sum())
    if vol<=1.e-9 or budget<=1.e-9:
        return x,m,0.,0.
    add=add*min(1.,budget/vol)
    y=x.copy();y[T,z]+=add
    net=u[1]+add
    v=m.copy()
    v[0]=np.maximum(-net,0.)
    v[1]=np.maximum(net,0.)
    v[2]=np.where(add>0.,net<0.,m[2])
    used=float(add.sum())
    return y,v,used*par[0]*(-par[2]-st[z,TF]),used


def apply(c,q,mode):
    root=int(c.topology[-1,0])
    x,f,g,credit=route_credit(q[2],q[4],c.topology,c.st,c.costs)
    m=q[5];budget=.9*credit
    if mode=="none":
        return (q[0]-g,q[1],x,q[3],f,m),"none",credit
    y,n,w,k=root_trial(x,m,c.st,c.costs,root,budget,False)
    chosen="start" if k else "none"
    if mode=="either":
        y1,n1,w1,_=uprate(x,m,c.st,c.costs,root,budget)
        if w1>w+1.e-7:
            y,n,w=y1,n1,w1
            chosen="uprate"
    w=(q[0]-g-w,q[1],y,q[3],f,n)
    assert guard(c,q,w,True)
    return w,chosen,credit


@njit(cache=True)
def route_sparse(x0,f0,topo,st,par,changed):
    x,f=x0.copy(),f0.copy()
    n,nt=x[T].shape
    root=int(topo[-1,0])
    dt=par[0]
    gain,credit=0.,0.
    local_supply=np.zeros(n);local_sink=np.zeros(n)
    supply=np.zeros(n);sink=np.zeros(n)
    export=np.zeros(n);take=np.zeros(n)
    to_sell=np.zeros(n);to_buy=np.zeros(n)
    visited=0
    for h in range(nt):
        if not changed[h]:
            continue
        visited+=1
        prev_credit=credit
        for k in range(n):
            local_supply[k]=max(0.,x[O,k,h])+max(0.,x[WW,k,h])+max(0.,x[SW,k,h])
            lo,_=tb(x,st,k,h)
            local_sink[k]=max(0.,x[T,k,h]-lo) if k!=root and st[k,TC]>0. else 0.
        supply[:]=local_supply
        sink[:]=local_sink
        for i in range(n-1):
            k,p,l,sg,cap=topo[i];k,p,l=int(k),int(p),int(l)
            flow=sg*f[l,h]
            export[k]=min(max(0.,cap-flow),max(-max(0.,cap+flow),supply[k]-sink[k]))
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
        if h+1<nt and credit>prev_credit+1.e-10:
            changed[h+1]=True
    return x,f,gain,credit,visited


def sparse(c,q):
    w,_,_=apply(c,q,"either")
    root=int(c.topology[-1,0])
    diff=np.abs(w[2][T]-q[2][T])>1.e-10
    diff[root]=False
    hits=np.any(diff,axis=0)
    active=hits.copy()
    active[1:] |= hits[:-1]
    active[:-1] |= hits[1:]
    x,f,g,credit,visited=route_sparse(w[2],w[4],c.topology,c.st,c.costs,active)
    v=(w[0]-g,w[1],x,w[3],f,w[5])
    assert guard(c,w,v,True)
    return v,visited,credit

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
    arms=("either","forward","sparse")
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
            assert np.isclose(c.costs[1],-c.costs[2],rtol=0.,atol=1.e-9)
            model=b.d.build_uc_model(data)
            row=dict(r,control=b.validate(data,c,q,model,0.))
            times={m:[] for m in arms};plans={}
            for rep in range(5):
                for m in (arms if (i+rep)%2==0 else arms[::-1]):
                    t0=perf_counter();plans[m]=(sparse(c,q) if m=="sparse" else repass(c,q,False) if m=="forward" else apply(c,q,m));times[m].append(perf_counter()-t0)
            f,sparse_plan=plans["forward"][0],plans["sparse"][0]
            assert all(np.allclose(x,y,atol=1.e-8,rtol=0.) for x,y in zip(f,sparse_plan))
            for label,(w,kind,credit) in plans.items():
                row[label]=dict(b.validate(data,c,w,model,median(times[label][1:])),
                                credit_mwh=float(credit*c.costs[0]),kind=kind)
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(m,row[m]["kind"],round(row[m]["eur"]-row["control"]["eur"])) for m in arms],flush=True)
    summ=dict(n=len(rows),
              max_audit=max(r[m]["audit"] for r in rows for m in ("control",*arms)))
    for m,b0 in (("forward","either"),("sparse","either"),("sparse","forward")):
        rr=summ[m+"__"+b0]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            v=np.array([r[m][k]-r[b0][k] for r in rows])
            rr[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                       lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)


if __name__=="__main__":
    main()