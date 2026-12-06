"""Fixed affine--ReLU ramp shortage with the same exact schedule checks."""
import argparse
import logging
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch

from . import benchmark_native_shutdown_ramp_distill as learner
from . import benchmark_native_shutdown_ramp_spare as phys
from .benchmark_native_combined_cut_teacher import start
from .benchmark_native_shutdown_combined_cut import (
    cover, d, headrooms,tb,
    T,U,V,TF,TK,TD,TS,TP,TU,O,SL,Q,PQ,DB,
)

EPS=1.e-8

@njit(cache=True)
def exact_menu(x,st,clean,joint,dt):
    # Fixed affine weight pairs [1,-1] on (planned power, stop/start
    # cap times the status), zero biases and ReLU as required by physics.
    p=x[T]
    n,nt=p.shape
    out=[]
    for k in range(n):
        for a in range(nt):
            if a==0 and st[k,TP]>st[k,TD]*st[k,TU]+EPS:
                continue
            left=0.
            if a>0:
                left=max(0.,p[k,a-1]-st[k,TD]*x[U,k,a-1])
                if left>EPS:
                    lo,_=tb(x,st,k,a-1)
                    if left>clean[k,a-1]+EPS or p[k,a-1]-left<lo-EPS:
                        continue
            total=clean_mwh=starts=0.
            for b in range(a+1,nt+1):
                h=b-1
                if x[U,k,h]<.5 or p[k,h]>joint[k,h]+EPS:
                    break
                total+=p[k,h]
                clean_mwh+=min(p[k,h],clean[k,h])
                starts+=x[V,k,h]
                right=0.
                if b<nt:
                    right=max(0.,p[k,b]-st[k,TS]*x[U,k,b])
                if left+right<=EPS or total<.05 or clean_mwh<.2*total:
                    continue
                if right>EPS:
                    lo,_=tb(x,st,k,b)
                    if right>clean[k,b]+EPS or p[k,b]-right<lo-EPS:
                        continue
                restart=x[U,k,b]-x[V,k,b] if b<nt else 0.
                gain=dt*st[k,TF]*(clean_mwh+left+right)+st[k,TK]*(starts-restart)
                if gain>0:
                    out.append((-gain,k,a,b))
    return out

def programmed(c,q):
    x,f=q[2],q[4]
    clean=cover.renewable_cover(x,f,c.topology)
    h=headrooms(x,c.st)
    aug=x.copy();aug[O]+=h
    joint=cover.renewable_cover(aug,f,c.topology)-h
    return [(k,a,b) for _,k,a,b in sorted(exact_menu(x,c.st,clean,joint,c.costs[0]))]

def call(kind,c,q,cap,student,mu,scale,fx):
    fn=phys.new_menu if kind=="physical" else learner.new_menu
    try:
        if kind=="physical":
            phys.new_menu=fx
            z,st=phys.next_stage(c,q,True,16)
            return z,st["checks"]
        learner.new_menu=fx
        z,n,_=learner.gate(c,q,cap,"distilled",student,mu,scale)
        return z,n
    finally:
        if kind=="physical":
            phys.new_menu=fn
        else:
            learner.new_menu=fn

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
    student=learner.net15()
    student.load_state_dict(weights["net"]);student.eval()
    mu,scale=(weights[k].numpy() for k in ("center","scale"))
    original=phys.new_menu
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,q=start(net,recipes,rank,ck,r)
            q,_=phys.continuation(c,q,True,16)
            base,st=phys.continuation(c,q,True,16)
            cap=min(4,16-st["checks"])
            model=d.build_uc_model(data)
            assert original(c,base)==programmed(c,base)
            row={}
            for kind,start_plan in (("physical",q),("distilled",base)):
                ts=[[],[]]
                result={}
                for j in range(6):
                    for arm in ((0,1) if (j+i)%2==0 else (1,0)):
                        t=perf_counter()
                        z,n=call(kind,c,start_plan,cap,student,mu,scale,(original,programmed)[arm])
                        ts[arm].append(perf_counter()-t)
                        if j==0:
                            result[arm]=(z,n)
                (old,nn),(new,n)=result[0],result[1]
                err=max(float(np.max(np.abs(old[k]-new[k]),initial=0.)) for k in (2,3,4))
                assert err<1.e-7 and nn==n
                assert np.array_equal(start_plan[2][SL],new[2][SL])
                assert np.array_equal(start_plan[2][[Q,PQ,DB],:,-1],new[2][[Q,PQ,DB],:,-1])
                row[kind]=dict(err=err,n=n,audit=d.audit_physical(data,new,model=model),
                               original=median(ts[0][1:]),programmed=median(ts[1][1:]))
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1, row,flush=True)
    rep={}
    for k in ("physical","distilled"):
        t=np.asarray([1000*(r[k]["programmed"]-r[k]["original"]) for r in rows])
        rep[k]=dict(n=len(rows),plan_max=max(r[k]["err"] for r in rows),
                    audit_max=max(r[k]["audit"] for r in rows),
                    med_ms=float(np.median(t)),p90_ms=float(np.quantile(t,.9)),faster=int(sum(t<0.)))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()