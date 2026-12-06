"""Shift fossil dispatch to the market anchor only against new fuel reductions."""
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
from .benchmark_native_decoder import T,U,V,TR,TS,TD,TM,TP,TU,TC,TF,TK,WW,SW,WI,SO,O
from .benchmark_native_signal_portfolio import guard


@njit(cache=True)
def local_credit(x0,st,par,root):
    """Minimum feasible thermal profile using local otherwise unused supply."""
    x=x0.copy()
    nz,nt=x[T].shape
    g,credit=0.,0.
    dt=par[0]
    for z in range(nz):
        if z==root or st[z,TC]<=0.:
            continue
        p=x[T,z]; on=x[U,z]; a=st[z]; r=a[TR]
        lo=np.maximum(a[TM]*on,p-x[O,z]-x[WW,z]-x[SW,z])
        if on[0]>.5 and a[TU]>.5:
            lo[0]=max(lo[0],a[TP]-r)
        for h in range(1,nt):
            if on[h]>.5 and on[h-1]>.5:
                lo[h]=max(lo[h],lo[h-1]-r)
        for h in range(nt-2,-1,-1):
            if on[h]>.5 and on[h+1]>.5:
                lo[h]=max(lo[h],lo[h+1]-r)
        for h in range(nt):
            v=max(0.,p[h]-lo[h])
            if v<=1.e-9:
                continue
            p[h]-=v
            vol=v
            for src,dst in ((O,-1),(WW,WI),(SW,SO)):
                used=min(x[src,z,h],vol)
                x[src,z,h]-=used
                if dst>=0:
                    x[dst,z,h]+=used
                vol-=used
                g+=dt*used*(par[6] if src==O else par[4])
            credit+=v
            g+=dt*v*a[TF]
    return x,g,credit


@njit(cache=True)
def root_trial(x0,m0,st,par,root,budget,programmed):
    """One contiguous interval, allowing only baseline-off hours."""
    x,m=x0.copy(),m0.copy()
    p=x0[T,root];on=x0[U,root];nt=len(on)
    a=st[root];r=a[TR]
    dt,tariff=par[0],-par[2]
    win=np.zeros(nt)
    best_a,best_b,best_g=-1,-1,0.
    if min(budget,a[TC])<=1.e-8 or tariff<=a[TF]:
        return x,m,best_g,0
    for s in range(nt):
        if on[s]>.5:continue
        for e in range(s+1,nt+1):
            if on[e-1]>.5:break
            if (e-s not in (1,3,6,12) and e<nt and on[e]<.5):
                continue
            lo=np.full(e-s,a[TM])
            hi=np.empty(e-s)
            for h in range(s,e):
                hi[h-s]=min(a[TC],par[12]-(m[1,h]-m[0,h]))
            prev_on=a[TU] if s==0 else on[s-1]
            prev_p=a[TP] if s==0 else p[s-1]
            next_on=on[e] if e<nt else 0.
            starts=1.-prev_on-next_on
            if prev_on>.5:
                hi[0]=min(hi[0],prev_p+r);lo[0]=max(lo[0],prev_p-r)
            else:
                hi[0]=min(hi[0],a[TS])
            if e<nt:
                if next_on>.5:
                    hi[-1]=min(hi[-1],p[e]+r);lo[-1]=max(lo[-1],p[e]-r)
                else:
                    hi[-1]=min(hi[-1],a[TD])
            for h in range(1,e-s):
                lo[h]=max(lo[h],lo[h-1]-r)
                hi[h]=b.clipmin(hi[h],hi[h-1]+r,programmed)
            for h in range(e-s-2,-1,-1):
                lo[h]=max(lo[h],lo[h+1]-r)
                hi[h]=b.clipmin(hi[h],hi[h+1]+r,programmed)
            amin,amax=lo.sum(),hi.sum()
            if np.any(hi+1.e-8<lo) or budget<amin-1.e-8:
                continue
            vol=min(amax,budget)
            gain=(tariff-a[TF])*dt*vol-a[TK]*starts
            if gain<=best_g+1.e-7:continue
            u=min(1.,max(0.,(vol-amin)/max(amax-amin,1.e-10)))
            for h in range(s,e):
                win[h]=lo[h-s]+u*(hi[h-s]-lo[h-s])
            best_a,best_b,best_g=s,e,gain
    if best_a>=0:
        for h in range(best_a,best_b):
            x[T,root,h]=win[h];x[U,root,h]=1.
            net=m[1,h]-m[0,h]+win[h]
            m[1,h]=max(net,0.);m[0,h]=max(-net,0.)
            m[2,h]=1. if net<0. else 0.
        last=a[TU]
        for h in range(nt):
            x[V,root,h]=max(0.,x[U,root,h]-last)
            last=x[U,root,h]
    return x,m,best_g,max(0,best_b-best_a)


def apply(c,q,mode):
    root=int(c.topology[-1,0])
    x,g,credit=local_credit(q[2],c.st,c.costs,root)
    m=q[5]
    length=0
    if mode>0:
        x,m,j,length=root_trial(x,m,c.st,c.costs,root,.9*credit,mode==2)
        g+=j
    w=(q[0]-g,q[1],x,q[3],q[4],m)
    assert guard(c,q,w,True)
    return w,credit*c.costs[0],length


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
    modes=("credit_only","swap","fixed_relu")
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
            times={a:[] for a in modes};plans={}
            for rep in range(5):
                for a in (modes if (i+rep)%2==0 else modes[::-1]):
                    t0=perf_counter();plans[a]=apply(c,q,modes.index(a));times[a].append(perf_counter()-t0)
            for x,y in zip(plans["fixed_relu"][0][2:],plans["swap"][0][2:]):
                assert np.allclose(x,y,atol=1.e-8,rtol=0.)
            for label,(w,credit,length) in plans.items():
                row[label]=dict(b.validate(data,c,w,model,median(times[label][1:])),
                                credit_mwh=float(credit),added_on_hours=int(length))
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,round(row["swap"]["credit_mwh"]),row["swap"]["added_on_hours"],
              [(a,round(row[a]["eur"]-row["control"]["eur"])) for a in modes],flush=True)
    summ=dict(n=len(rows),credit_cases=sum(r["swap"]["credit_mwh"]>1e-6 for r in rows),
              swap_cases=sum(r["swap"]["added_on_hours"]>0 for r in rows),
              max_audit=max(r[a]["audit"] for r in rows for a in ("control",*modes)))
    for a,b0 in (("credit_only","control"),("swap","credit_only"),("swap","control"),("fixed_relu","swap")):
        m=summ[a+"__"+b0]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            v=np.array([r[a][k]-r[b0][k] for r in rows])
            m[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1e-6).sum()),higher=int((v>1e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)


if __name__=="__main__":
    main()