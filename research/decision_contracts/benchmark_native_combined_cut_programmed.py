"""Test fixed ReLU weights for the hour-level shortage inputs to a frozen student."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch
from torch import nn
from . import benchmark_native_combined_cut_rank as s
from .benchmark_native_combined_cut_teacher import (
    cover, d, start, features, widened_menu, headrooms,
    T,U,V,TF,TK,TD,TS,O,SL,Q,PQ,DB,
)

@njit(cache=True)
def programmed_features(x,clean,joint,st,menu):
    # Hidden weights [1,-1], bias zero on [p, clean]. Its ReLU
    # gives missing power; fixed linear readout [1,-1] on [p, missing]
    # gives covered power. Reductions and queue sorting stay outside.
    y=np.zeros((len(menu),16),dtype=np.float32)
    for i in range(len(menu)):
        k,a,b=menu[i]
        p_total=used_total=missing=missing_peak=peak=margin_total=0.
        margin_min=np.inf
        starts=0.
        for h in range(a,b):
            p=x[T,k,h]
            need=max(0.,p-clean[k,h])
            used=p-need
            v=joint[k,h]-p
            p_total+=p
            used_total+=used
            missing+=need
            missing_peak=max(missing_peak,need)
            peak=max(peak,p)
            margin_min=min(margin_min,v)
            margin_total+=v
            starts+=x[V,k,h]
        if b<x.shape[2]:
            starts-=x[U,k,b]-x[V,k,b]
        row=(p_total,used_total,missing,missing_peak,margin_min,
             margin_total/(b-a),peak,float(a),float(b-a),float(x.shape[2]-b),starts,
             st[k,TF],st[k,TK],st[k,TD],st[k,TS],float(i))
        for j in range(16):
            y[i,j]=row[j]
    return y

def programmed(c,q,menu):
    x,f=q[2],q[4]
    clean=cover.renewable_cover(x,f,c.topology)
    spare=headrooms(x,c.st)
    aug=x.copy()
    aug[O]+=spare
    joint=cover.renewable_cover(aug,f,c.topology)-spare
    return programmed_features(x,clean,joint,c.st,np.asarray(menu,dtype=np.int64).reshape(-1,3))

def run(c,q,net,center,scale,fx):
    old=s.features
    try:
        s.features=fx
        z,n=s.gate(c,q,"distilled",net,center,scale)
    finally:
        s.features=old
    return z,n

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","student","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    weights=torch.load(opt.student,weights_only=True)
    student=nn.Sequential(nn.Linear(16,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
    student.load_state_dict(weights["net"])
    student.eval()
    mu,scale=(weights[k].numpy() for k in ("center","scale"))
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,q=start(net,recipes,rank,ck,r)
            m=d.build_uc_model(data)
            menu=widened_menu(c,q)[:64]
            before,after=features(c,q,menu),programmed(c,q,menu)
            assert np.allclose(before,after,rtol=1.e-6,atol=1.e-6)
            plans,ts={},[[],[]]
            for j in range(6):
                for a in ((0,1) if (i+j)%2==0 else (1,0)):
                    t=perf_counter()
                    z,n=run(c,q,student,mu,scale,(features,programmed)[a])
                    ts[a].append(perf_counter()-t)
                    if j==0:plans[a]=(z,n)
            (b,bn),(z,zn)=plans[0],plans[1]
            assert bn==zn
            err=max(float(np.max(np.abs(b[k]-z[k]),initial=0.)) for k in (2,3,4))
            assert err<1.e-7
            assert np.array_equal(q[2][SL],z[2][SL])
            assert np.array_equal(q[2][[Q,PQ,DB],:,-1],z[2][[Q,PQ,DB],:,-1])
            row=dict(checks=zn,feature_error=float(np.max(np.abs(before-after),initial=0.)),
                     plan_error=err, audit=d.audit_physical(data,z,model=m),
                     original=median(ts[0][1:]),programmed=median(ts[1][1:]))
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1,row,flush=True)
    t=np.asarray([1000*(r["programmed"]-r["original"]) for r in rows])
    rep=dict(n=len(rows),max_feature=max(r["feature_error"] for r in rows),
             max_plan=max(r["plan_error"] for r in rows),max_audit=max(r["audit"] for r in rows),
             med_ms=float(np.median(t)),p90_ms=float(np.quantile(t,.9)),faster=int(sum(t<0)))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()