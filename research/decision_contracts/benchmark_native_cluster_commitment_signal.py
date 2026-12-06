"""Offer grouped shutdowns upstream only when their shared surplus can cover them."""
from argparse import ArgumentParser
from contextlib import contextmanager
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_shutdown_cover import renewable_cover
from .benchmark_native_joint_ramp_credit import route_targets
from .benchmark_native_decoder import T,U,V,TF,TK,TD,TS,TP,TU
from .benchmark_native_signal_portfolio import guard


@njit(cache=True)
def individual(x,f,st,topo):
    reach=renewable_cover(x,f,topo)
    nz,nt=x[T].shape
    spans=(3,6,12)
    out=[]
    for z in range(nz):
        for size in spans:
            for a in range(nt-size+1):
                e=a+size
                pin=st[z,TP] if a==0 else x[T,z,a-1]
                up=st[z,TU] if a==0 else x[U,z,a-1]
                if pin>st[z,TD]*up+1.e-7 or (e<nt and x[T,z,e]>st[z,TS]*x[U,z,e]+1.e-7):
                    continue
                q=x[T,z,a:e]
                if np.min(x[U,z,a:e])<.5 or np.max(q-reach[z,a:e])>1.e-7:
                    continue
                removed=x[V,z,a:e].sum()
                added=(x[U,z,e]-x[V,z,e]) if e<nt else 0.
                g=q.sum()*st[z,TF]+(removed-added)*st[z,TK]
                if g>1.e-7:
                    out.append((float(z),float(a),float(e),g))
    return out


def offer(c,q,mode):
    choices=sorted(individual(q[2],q[4],c.st,c.topology),key=lambda a:(-a[-1],*a[:3]))
    if not choices:
        return [],0.
    if mode=="single":
        return [tuple(map(int,choices[0][:3]))],choices[0][-1]
    # At most 4 units in one tree neighborhood of diameter four links,
    # sharing a window; test common cover exactly, not per-unit headroom twice.
    parent=np.full(len(c.st),-1,dtype=int)
    for k,p,*_ in c.topology:
        parent[int(k)]=int(p)
    def ancestors(k):
        a=[k]
        for _ in range(2):
            k=parent[k]
            if k<0:break
            a.append(k)
        return a
    slots={}
    for z,a,e,g in choices:
        z,a,e=int(z),int(a),int(e)
        for root in ancestors(z):
            slots.setdefault((root,a,e),[]).append((z,g))
    options=sorted(((-sum(g for _,g in pairs[:4]),slot,pairs[:4])
                    for slot,pairs in slots.items() if len(pairs)>1),key=lambda a:a[:2])
    x=q[2]
    targets=np.zeros_like(x[T])
    best=[];best_score=0.
    for _,(_,a,e),pairs in options[:8]:
        good=[];score=0.
        targets[:]=0.
        for z,g in pairs:
            targets[z,a:e]=x[T,z,a:e]
            moved,_,_,_=route_targets(x,q[4],c.topology,c.st,c.costs,targets,False)
            if np.max(np.abs(x[T]-moved[T]-targets))<1.e-7:
                good.append((z,a,e));score+=g
            else:
                targets[z,a:e]=0.
        if len(good)>1 and score>best_score:
            best=good;best_score=score
    return best,best_score


@contextmanager
def install(mode):
    base=b.d.base
    ret=[0,0.]
    if mode!="control":
        def inject(net,r):
            data,c,q,y,tr=base(net,r)
            picks,score=offer(c,q,mode)
            ret[:]=[len(picks),score]
            if picks:
                y=y.copy()
                for z,a,e in picks:
                    y[z,a:e,0]=-1.5
                q=b.d.dispatch(c,y)
            return data,c,q,y,tr
        b.d.base=inject
    try:
        yield ret
    finally:
        b.d.base=base


def run(net,recipes,rank,ck,r,mode):
    with install(mode) as signal:
        memo=b.PathCache()
        data,c,q=b.base_plan(net,recipes,rank,ck,r,memo)
        q=b.extend(c,q,14,memo)
        t,_,_=b.apply_tree(c,q,False)
        q,_,_=b.policy(c,q,memo(c,14),memo(c,4),"bridge",t)
        return data,c,q,signal


def main():
    parser=ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    arms=("control","single","cluster")
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            times={m:[] for m in arms};plans={}
            for rep in range(3):
                for m in (arms if (i+rep)%2==0 else arms[::-1]):
                    t=perf_counter();plans[m]=run(net,recipes,rank,ck,r,m);times[m].append(perf_counter()-t)
            data,c,q,_=plans["control"]
            model=b.d.build_uc_model(data)
            row=dict(r,control=b.validate(data,c,q,model,median(times["control"][1:])))
            for m in arms[1:]:
                _,_,w,signal=plans[m]
                keep=w[0]<q[0]-1.e-7 and guard(c,q,w,True)
                row[m]=dict(b.validate(data,c,w,model,median(times[m][1:])),
                            units=int(signal[0]),optimistic_eur=float(signal[1]),keep=bool(keep))
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(m,row[m]["units"],row[m]["keep"],round(row[m]["eur"]-row["control"]["eur"])) for m in arms[1:]],flush=True)
    s=dict(n=len(rows),max_audit=max(r[m]["audit"] for r in rows for m in arms))
    for m in arms[1:]:
        rr=s[m]=dict(active=sum(r[m]["units"]>0 for r in rows),kept=sum(r[m]["keep"] for r in rows))
        for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            v=np.array([r[m][k]-r["control"][k] for r in rows])
            kept=np.array([d if r[m]["keep"] else 0. for d,r in zip(v,rows,strict=True)])
            rr[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                       guarded_total=float(kept.sum()),lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(s,indent=2))
    print(s,flush=True)


if __name__=="__main__":
    main()