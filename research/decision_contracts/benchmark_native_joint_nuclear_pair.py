"""Shift a whole day's dispatch from a fossil unit to a nuclear donor."""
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
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_decoder import T,U,V,N,NK,NC,TM,TF,TR,TS,TD,TP,TU
from .benchmark_native_coordinate import tb,nb
from .benchmark_native_signal_portfolio import guard


@njit(cache=True)
def cap_envelope(raw,lower,upper,programmed):
    """Greatest nonnegative x with box caps and interval bounds on differences."""
    x=raw.copy()
    for h in range(1,len(x)):
        x[h]=b.clipmin(x[h],x[h-1]+upper[h],programmed)
    for h in range(len(x)-2,-1,-1):
        x[h]=b.clipmin(x[h],x[h+1]-lower[h+1],programmed)
    return x


@njit(cache=True)
def shift_profile(x,f,st,k,j,rr,joint,programmed):
    hmax=x.shape[2]
    raw=np.zeros(hmax);lo=np.zeros(hmax);hi=np.zeros(hmax)
    fs=st[k];ns=st[j];nr=.5*ns[NC]
    for h in range(hmax):
        pp=fs[TP] if h==0 else x[T,k,h-1]
        up=fs[TU] if h==0 else x[U,k,h-1]
        now=x[T,k,h];on=x[U,k,h];start=x[V,k,h]
        rise=fs[TR]*up+fs[TS]*start
        fall=fs[TR]*on+fs[TD]*(up-on+start)
        raw[h]=max(0.,min(now-fs[TM]*on,ns[NC]-x[N,j,h],room_path(f,rr,h)))
        if h==0:
            raw[h]=min(raw[h],max(0.,now-pp+fall))
        else:
            dd=x[N,j,h]-x[N,j,h-1]
            lo[h]=min(0.,max(now-pp-rise,-nr-dd))
            hi[h]=max(0.,min(now-pp+fall,nr-dd))
    if joint:
        return cap_envelope(raw,lo,hi,programmed)
    # Exact coordinate control: previous accepted hourly changes are applied.
    fossil=x[T,k].copy();nuclear=x[N,j].copy()
    for h in range(hmax):
        m,_=tb(x,st,k,h)
        _,n=nb(x,st,j,h)
        z=max(0.,min(raw[h],x[T,k,h]-m,n-x[N,j,h]))
        raw[h]=z
        x[T,k,h]-=z
        x[N,j,h]+=z
    for h in range(hmax):
        x[T,k,h]=fossil[h]
        x[N,j,h]=nuclear[h]
    return raw


@njit(cache=True)
def select(x0,f0,st,par,rr,ix,joint,programmed,cap):
    x,f=x0.copy(),f0.copy()
    n,nh=x[T].shape
    g,vol=0.,0.
    done=0
    for _ in range(cap):
        best=0.;best_row=-1;best_z=-1;best_j=-1;profile=np.zeros(nh)
        for k in range(n):
            if np.max(x[T,k]-st[k,TM]*x[U,k])<=1.e-7:
                continue
            for rid in ix[k]:
                if rid<0:break
                p=rr[rid];j=int(p[0,0])
                spread=st[k,TF]-st[j,NK]
                if st[j,NC]<=1.e-8 or spread<=1.e-8 or np.max(st[j,NC]-x[N,j])<=1.e-7:
                    continue
                q=shift_profile(x,f,st,k,j,p,joint,programmed)
                gain=spread*par[0]*q.sum()
                if gain>best+1.e-7:
                    profile=q
                    best,best_row,best_z,best_j=gain,rid,k,j
        if best_row<0:
            break
        for h in range(nh):
            if profile[h]>1.e-10:
                x[T,best_z,h]-=profile[h]
                x[N,best_j,h]+=profile[h]
                send_path(f,rr[best_row],h,profile[h])
        g+=best
        vol+=par[0]*profile.sum()
        done+=1
    return x,f,g,vol,done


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
    arms=("onehour","joint","fixed_relu")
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
            rr,ix=memo(c,14)
            model=b.d.build_uc_model(data)
            row=dict(r,control=b.validate(data,c,q,model,0.))
            times={m:[] for m in arms};plans={}
            for rep in range(5):
                for m in (arms if (i+rep)%2==0 else arms[::-1]):
                    t0=perf_counter()
                    x,f,g,vol,k=select(q[2],q[4],c.st,c.costs,rr,ix,m!="onehour",m=="fixed_relu",2)
                    w=(q[0]-g,q[1],x,q[3],f,q[5])
                    times[m].append(perf_counter()-t0)
                    assert guard(c,q,w,True)
                    plans[m]=(w,vol,k)
            for x,y in zip(plans["joint"][0][2:],plans["fixed_relu"][0][2:]):
                assert np.allclose(x,y,atol=1.e-7,rtol=0.)
            for label,(w,vol,k) in plans.items():
                row[label]=dict(b.validate(data,c,w,model,median(times[label][1:])),
                                mwh=float(vol),moves=int(k))
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(m,round(row[m]["mwh"],3),round(row[m]["eur"]-row["control"]["eur"])) for m in arms],flush=True)
    summ=dict(n=len(rows),max_audit=max(r[m]["audit"] for r in rows for m in ("control",*arms)))
    for m,b0 in (("onehour","control"),("joint","onehour"),("joint","control"),("fixed_relu","joint")):
        rr=summ[m+"__"+b0]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            v=np.array([r[m][k]-r[b0][k] for r in rows])
            rr[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                       lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)


if __name__=="__main__":
    main()