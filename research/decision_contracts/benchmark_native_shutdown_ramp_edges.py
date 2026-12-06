"""Open additional shutdown windows through bounded adjacent-hour reductions."""
import argparse
import logging
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
from numba import njit
from .benchmark_native_shutdown_combined_cut import (
    cover, bridge, d, run, attempt, tb, headrooms, continuation, widened_menu,
    T,U,V,TF,TK,TD,TS,TP,TU,O,SL,Q,PQ,DB,
)
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_decoder import WW,SW,WI,SO

EPS=1.e-8

@njit(cache=True)
def boundary(x,f,st,cost,rr,ix,k,h,cap):
    dx=x[T,k,h]-cap
    if dx<=EPS:
        return True,0.
    lo,_=tb(x,st,k,h)
    if cap<lo-EPS:
        return False,0.
    left=dx
    gain=0.
    for ri in ix[k]:
        if ri<0 or left<=EPS:
            break
        path=rr[ri]
        j=int(path[0,0])
        room=max(0.,room_path(f,path,h))
        for source in (O,WW,SW):
            z=min(left,x[source,j,h],room)
            if z<=EPS:
                continue
            x[source,j,h]-=z
            if source==WW:
                x[WI,j,h]+=z
            elif source==SW:
                x[SO,j,h]+=z
            send_path(f,path,h,z)
            gain+=cost[0]*z*(st[k,TF]+(cost[6] if source==O else cost[4]))
            left-=z
            room-=z
    if left>EPS:
        return False,0.
    x[T,k,h]-=dx
    return True,gain

def edge_attempt(c,q,a,rd,rb):
    k,l,h=a
    x,f=q[2].copy(),q[4].copy()
    total=0.
    if l>0:
        ok,g=boundary(x,f,c.st,c.costs,*rd,k,l-1,c.st[k,TD]*x[U,k,l-1])
        if not ok:
            return q,0.
        total+=g
    if h<x.shape[2]:
        ok,g=boundary(x,f,c.st,c.costs,*rd,k,h,c.st[k,TS]*x[U,k,h])
        if not ok:
            return q,0.
        total+=g
    t=(q[0]-total,q[1],x,q[3],f,q[5])
    z,g,_=attempt(c,t,a,rd,rb)
    # Adjacent-hour changes can only be committed together with the shutdown.
    return (z,total+g) if g>EPS else (q,0.)

def new_menu(c,q):
    x,f=q[2],q[4]
    clean=cover.renewable_cover(x,f,c.topology)
    head=headrooms(x,c.st)
    aug=x.copy();aug[O]+=head
    joint=cover.renewable_cover(aug,f,c.topology)-head
    nt=x.shape[2]
    p=x[T]
    score=[]
    for k in range(len(c.st)):
        st=c.st[k]
        down=np.maximum(0.,p[k]-st[TD]*x[U,k])
        up=np.maximum(0.,p[k]-st[TS]*x[U,k])
        for a in range(nt):
            if a==0 and st[TP]>st[TD]*st[TU]+EPS:
                continue
            left=down[a-1] if a else 0.
            if left>EPS:
                lo,_=tb(x,c.st,k,a-1)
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
                right=up[b] if b<nt else 0.
                if left+right<=EPS or total<.05 or clean_mwh<.2*total:
                    continue
                if right>EPS:
                    lo,_=tb(x,c.st,k,b)
                    if right>clean[k,b]+EPS or p[k,b]-right<lo-EPS:
                        continue
                restart=x[U,k,b]-x[V,k,b] if b<nt else 0.
                gain=c.costs[0]*st[TF]*(clean_mwh+left+right)+st[TK]*(starts-restart)
                if gain>0:
                    score.append((-gain,k,a,b))
    return [(k,a,b) for _,k,a,b in sorted(score)]

def next_stage(c,q,enabled,cap=16):
    if not enabled:
        z,stats=continuation(c,q,True,cap)
        return z,dict(**stats,edge_moves=0,edge_checks=0)
    # Split the budget only when there are newly enabled candidates.
    # This preserves the original comparison when the menu is empty.
    new=new_menu(c,q)
    z,old=continuation(c,q,True,cap if not new else cap-min(len(new),4))
    if not new:
        return z,dict(**old,edge_moves=0,edge_checks=0)
    rd,rb=cover.prepare(c,14),cover.prepare(c,8)
    n=moves=0
    for a in new:
        if n>=min(len(new),4):
            break
        k,l,h=a
        if not np.all(z[2][U,k,l:h]>.5):
            continue
        z,g=edge_attempt(c,z,a,rd,rb)
        n+=1
        moves+=int(g>EPS)
    old.update(checks=old["checks"]+n,moves=old["moves"]+moves,
               edge_checks=n,edge_moves=moves,edge_menu=len(new))
    return z,old

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,q=cover.plan(net,recipes,rank,ck,r,"mixed")
            q,*_=cover.apply(c,q,"cover",128)
            q,_=bridge(c,q,4,64)
            q,_=bridge(c,q,8,64)
            q,_=run(c,q,True,16)
            q,_=continuation(c,q,True,16)
            model=d.build_uc_model(data)
            row=dict(r,baseline=dict(d.metrics(c,q,0.),audit=d.audit_physical(data,q,model=model)))
            ts={name:[] for name in ("control","reallocation")}
            for j in range(4):
                order=("control","reallocation") if (j+i)%2==0 else ("reallocation","control")
                for arm in order:
                    t=perf_counter()
                    z,stats=next_stage(c,q,arm=="reallocation",16)
                    ts[arm].append(perf_counter()-t)
                    if j==0:
                        assert np.array_equal(z[2][SL],q[2][SL])
                        assert np.array_equal(z[2][[Q,PQ,DB],:,-1],q[2][[Q,PQ,DB],:,-1])
                        row[arm]=dict(d.metrics(c,z,0.),**stats,audit=d.audit_physical(data,z,model=model))
            for arm in ts:
                row[arm]["seconds"]=median(ts[arm][1:])
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1,row["reallocation"]["reallocations"],row["reallocation"]["edge_moves"],round(row["reallocation"]["eur"]-row["control"]["eur"]),flush=True)
    rep=dict(n=len(rows),reallocating_cases=sum(row["reallocation"]["reallocations"]>0 for row in rows),
             max_audit=max(row[k]["audit"] for row in rows for k in ("control","reallocation")), edge_checked=sum(row["reallocation"]["edge_checks"] for row in rows),edge_accepted=sum(row["reallocation"]["edge_moves"] for row in rows), edge_grids=sum(row["reallocation"]["edge_moves"]>0 for row in rows))
    for k in ("eur","ens","direct_co2_t","seconds","checks","moves"):
        z=np.array([row["reallocation"][k]-row["control"][k] for row in rows])
        rep[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.9)),total=float(z.sum()),
                    lower=int((z< -1.e-6).sum()),higher=int((z>1.e-6).sum()))
    for arm in ("control","reallocation"):
        rep[arm+"_vs_preserved_base"]={}
        for k in ("eur","ens","direct_co2_t"):
            z=np.array([row[arm][k]-row["baseline"][k] for row in rows])
            rep[arm+"_vs_preserved_base"][k]=dict(med=float(np.median(z)),total=float(z.sum()),lower=int(sum(z< -1.e-6)),higher=int(sum(z>1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()
