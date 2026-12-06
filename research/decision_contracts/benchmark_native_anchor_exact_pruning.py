"""Audited exact pruning of the small anchor interval catalogue."""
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
from .benchmark_native_decoder import T,U,V,TR,TS,TD,TM,TP,TU,TC,TF,TK


@njit(cache=True)
def scan(x0,m0,st,par,root,budget,programmed):
    """Same catalogue and tie-breaking; rule out uneconomic intervals cheaply."""
    p=x0[T,root];on=x0[U,root];nt=len(on)
    a=st[root];r=a[TR];fee=a[TK];margin=par[0]*(-par[2]-a[TF])
    if min(budget,a[TC])<=1.e-8 or margin<=0.:
        return x0,m0,0.,0,0,0
    best_a,best_b,best_g=-1,-1,0.
    install=np.zeros(nt);upper=np.minimum(a[TC],par[12]-(m0[1]-m0[0]))
    lo=np.empty(nt);hi=np.empty(nt)
    considered,closed=0,0
    for s in range(nt):
        if on[s]>.5:continue
        prev_on=a[TU] if s==0 else on[s-1]
        prev_p=a[TP] if s==0 else p[s-1]
        first_hi=prev_p+r if prev_on>.5 else a[TS]
        first_lo=max(a[TM],prev_p-r) if prev_on>.5 else a[TM]
        first_hi=min(first_hi,upper[s])
        if first_hi<first_lo-1.e-8:continue
        sum_hi=0.
        for e in range(s+1,nt+1):
            n=e-s
            if on[e-1]>.5 or upper[e-1]<a[TM]-1.e-8 or budget<a[TM]*n-1.e-8:
                break
            sum_hi+=(first_hi if n==1 else upper[e-1])
            if (n not in (1,3,6,12) and e<nt and on[e]<.5):
                continue
            considered+=1
            next_on=on[e] if e<nt else 0.
            starts=1.-prev_on-next_on
            last_hi=first_hi if n==1 else upper[e-1]
            last_lo=a[TM]
            if e<nt:
                last_hi=min(last_hi,p[e]+r if next_on>.5 else a[TD])
                last_lo=max(last_lo,p[e]-r) if next_on>.5 else last_lo
            if last_hi<last_lo-1.e-8:
                continue
            opt=sum_hi-((first_hi if n==1 else upper[e-1])-last_hi)
            if margin*min(opt,budget)-fee*starts<=best_g+1.e-7:
                continue
            lo[:n]=a[TM]
            hi[:n]=upper[s:e]
            hi[0]=first_hi;lo[0]=first_lo
            hi[n-1]=last_hi;lo[n-1]=max(lo[n-1],last_lo)
            for h in range(1,n):
                lo[h]=max(lo[h],lo[h-1]-r)
                hi[h]=b.clipmin(hi[h],hi[h-1]+r,programmed)
            for h in range(n-2,-1,-1):
                lo[h]=max(lo[h],lo[h+1]-r)
                hi[h]=b.clipmin(hi[h],hi[h+1]+r,programmed)
            closed+=1
            amin,amax=lo[:n].sum(),hi[:n].sum()
            if np.any(hi[:n]+1.e-8<lo[:n]) or budget<amin-1.e-8:
                continue
            vol=min(amax,budget)
            gain=margin*vol-fee*starts
            if gain<=best_g+1.e-7:continue
            u=min(1.,max(0.,(vol-amin)/max(amax-amin,1.e-10)))
            for h in range(n):
                install[s+h]=lo[h]+u*(hi[h]-lo[h])
            best_a,best_b,best_g=s,e,gain
    if best_a<0:
        return x0,m0,0.,0,considered,closed
    x,m=x0.copy(),m0.copy()
    for h in range(best_a,best_b):
        x[T,root,h]=install[h];x[U,root,h]=1.
        net=m[1,h]-m[0,h]+install[h]
        m[1,h]=max(net,0.);m[0,h]=max(-net,0.)
        m[2,h]=1. if net<0. else 0.
    last=a[TU]
    for h in range(nt):
        x[V,root,h]=max(0.,x[U,root,h]-last)
        last=x[U,root,h]
    return x,m,best_g,best_b-best_a,considered,closed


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
            x,f,g,credit=route_credit(q[2],q[4],c.topology,c.st,c.costs)
            root=int(c.topology[-1,0])
            args=(x,q[5],c.st,c.costs,root,.9*credit)
            times=[[],[],[]];outputs=[]
            for rep in range(17):
                values={}
                for a in ((0,1,2) if (i+rep)%2==0 else (2,1,0)):
                    t0=perf_counter()
                    values[a]=root_trial(*args,False) if a==0 else scan(*args,a==2)
                    times[a].append(perf_counter()-t0)
                outputs=[values[a] for a in (0,1,2)]
            ref=outputs[0]
            for cand in outputs[1:]:
                assert all(np.allclose(aa,bb,atol=1.e-8,rtol=0.)
                           for aa,bb in zip(ref,cand[:4],strict=True))
            d=dict(zip(("full","pruned","programmed"),[median(t[2:]) for t in times]))
            w=(q[0]-g-ref[2],q[1],ref[0],q[3],f,ref[1])
            row=dict(r,metrics=b.validate(data,c,w,model,d["pruned"]),checks=outputs[1][4:],
                      times=d,credit=float(credit),n_hours=int(ref[3]))
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,row["checks"],row["n_hours"],flush=True)
    summ=dict(n=len(rows),considered=sum(r["checks"][0] for r in rows),
              ramp_checks=sum(r["checks"][1] for r in rows),
              max_audit=max(r["metrics"]["audit"] for r in rows))
    for k in ("full","pruned","programmed"):
        v=np.array([r["times"][k] for r in rows])
        d=v-np.array([r["times"]["full"] for r in rows])
        summ[k]=dict(med_s=float(np.median(v)),med_delta_s=float(np.median(d)),
                     p90_delta_s=float(np.quantile(d,.9)),faster=int((d<0.).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)


if __name__=="__main__":
    main()