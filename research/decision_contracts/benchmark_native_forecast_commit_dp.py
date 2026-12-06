"""Test upstream thermal proposals against the complete storage-aware hybrid."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
from contextlib import contextmanager
from numba import njit
from . import benchmark_native_joint_queue_salvage as e
from .benchmark_native_route_service_tree import route_service
from .benchmark_native_decoder import D,S,W,R,NM,TC,BP,BE,BI,BR,BL,BH,T,U,O,SL,limits,storage

a=e.a
CAP=e.CAP


@njit(cache=True)
def reserve_for_nonlocal(dyn,st,par,enabled):
    # Hourly unavoidable injections, before thermal choices. Reserve the
    # original terminal battery range, even in this only advisory pass.
    local=dyn[:,:,S]+dyn[:,:,W]+dyn[:,:,R]+st[:,NM].copy().reshape((-1,1))-dyn[:,:,D]
    if not enabled:return local
    dt,ec,ed=par[0],par[7],par[8]
    n,H=local.shape
    for z in range(n):
        if min(st[z,BP],st[z,BE])<=1.e-6:continue
        bd=limits(st[z],H,dt,BP,BE,BR,BL,BH,ec,ed)
        soc=st[z,BI]
        for h in range(H):
            # Charge only from the actual advisory surplus; discharge only
            # against the local advisory deficit. Existing feasibility
            # primitive tightens cumulative deliveries and final inventory.
            ch,dis,soc=storage(st[z],BP,BE,BR,ec,ed,soc,dt,local[z,h],bd[h,0],bd[h,1])
            local[z,h]+=dis-ch
    return local


from .benchmark_native_decoder import TM,TR,TS,TD,TP,TU,TF,TK


@njit(cache=True)
def unit_path(need, target, st):
    """Finite-state forward minimization of one advisory unit trajectory."""
    H=len(need)
    L=10+H
    states=np.zeros(L)
    for k in range(1,10):
        states[k]=st[TM]+(st[TC]-st[TM])*(k-1)/8.
    states[10:]=target
    loss=np.full((H,L),np.inf)
    before=np.full((H,L),-1)
    fuel=st[TF]
    reserve_value=max(50.,2.5*fuel)
    for h in range(H):
        for k in range(L):
            p=states[k]
            if 1.e-8<p<st[TM]-1.e-8:continue
            u=p>1.e-8
            end=1 if h==0 else L
            v=reserve_value*max(0.,need[h]-p)+fuel*p
            # Mild tie-break towards the frozen learned dispatch in states
            # providing the same service and operating costs.
            v+=.015*fuel*abs(p-target[h])
            for i in range(end):
                last=st[TP] if h==0 else states[i]
                last_on=st[TU]>.5 if h==0 else last>1.e-8
                if u and last_on and abs(p-last)>st[TR]+1.e-8:continue
                if u and not last_on and p>st[TS]+1.e-8:continue
                if not u and last_on and last>st[TD]+1.e-8:continue
                previous=0. if h==0 else loss[h-1,i]
                v0=previous+v+(st[TK] if u and not last_on else 0.)
                if v0<loss[h,k]:
                    loss[h,k]=v0
                    before[h,k]=i
    k=np.argmin(loss[-1])
    if not np.isfinite(loss[-1,k]):return target
    chosen=target.copy()
    for h in range(H-1,-1,-1):
        chosen[h]=states[k]
        k=before[h,k]
    return chosen


def propose(c,q,y,mode):
    forecast=reserve_for_nonlocal(c.dyn,c.st,c.costs,True)
    if mode=="tree":
        xa=np.zeros_like(q[2]);f=np.zeros_like(q[4])
        xa[O]=np.maximum(forecast,0.)
        xa[SL]=np.maximum(-forecast,0.)
        clean,_,_,_=route_service(xa,f,c.topology,c.costs,False)
        need=clean[SL]
    else:
        need=np.maximum(-forecast,0.)
    cap=c.st[:,TC,None]
    z=y.copy()
    root=int(c.topology[-1,0])
    count=derated=0
    queue=[]
    for k in range(len(cap)):
        if k==root or cap[k,0]<=1.e-6:continue
        old=q[2][T,k]
        x=unit_path(need[k],old,c.st[k])
        # Do not impose global bias on every node simultaneously. Retain the
        # 12 largest offers; the rest of the learned trajectory stays frozen.
        removed=(x<=1.e-8)&(old>1.e-8)&(need[k]<=np.minimum(.02*cap[k,0],5.))
        less=(x<old-1.e-8)&(x>1.e-8)&~removed
        spare=np.maximum(0.,old-x)
        vol=spare[removed|less].sum()
        if vol<=1.e-8:continue
        # Upstream volume is an offer score, not a realized objective gain.
        priority=vol*c.st[k,TF]+np.minimum(q[2][O,k,removed],old[removed]).sum()*max(0.,c.costs[6])
        queue.append((-priority,k,removed,less,x))
    for _,k,removed,less,x in sorted(queue,key=lambda t:t[:2])[:12]:
        z[k,removed,0]=-2.
        z[k,less,1]=np.minimum(z[k,less,1],x[less]/cap[k,0]-.70)
        count+=int(np.sum(removed));derated+=int(np.sum(less))
    return z,count,derated


@contextmanager
def installed(mode):
    old=a.d.base
    ret=[0,0]
    if mode!="control":
        def inject(net,r):
            data,c,q,y,tr=old(net,r)
            y,k,m=propose(c,q,y,mode)
            ret[:]=[k,m]
            if k or m:q=a.d.dispatch(c,y)
            return data,c,q,y,tr
        a.d.base=inject
    try:
        yield ret
    finally:
        a.d.base=old


def execute(net,recipes,rank,ck,r,arm):
    with installed(arm) as edits:
        ans=e.execute(net,recipes,rank,ck,r,"salvage")
    return dict(ans,forecast_shutdown=edits[0],forecast_derate=edits[1])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    records=json.loads(opt.cohort.read_bytes())["test"]
    ids=[r["scenario_id"] for r in records]
    assert len(set(ids))==len(ids)==24
    protocol=dict(ids=ids,script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget=CAP)
    fn=opt.out/"protocol.json"
    if fn.exists():assert json.loads(fn.read_bytes())==protocol
    else:fn.write_text(json.dumps(protocol))
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    arms=("control","local","tree")
    rows=[]
    for i,it in enumerate(records):
        uid=it["scenario_id"]
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            r=dict(file=it["path"],uuid=uid)
            row={};times={arm:[] for arm in arms}
            for h in range(3):
                j=(i+h)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter()
                    row[arm]=execute(net,recipes,rank,ck,r,arm)
                    times[arm].append(perf_counter()-t)
            for arm in arms:row[arm]["seconds"]=median(times[arm][1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["control"]["eur"]),row[k]["realized_moves"]) for k in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("local","control"),("tree","control"),("tree","local")):
        d=rep[arm+"_vs_"+base]={}
        d["same_plan"]=sum(r[arm]["plan"]==r[base]["plan"] for r in rows)
        d["same_menu"]=sum(r[arm]["actions"]==r[base]["actions"] for r in rows)
        for k in ("eur","ens","direct_co2_t","seconds","forecast_shutdown","forecast_derate"):
            x=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),total=float(x.sum()),
                      lower=int((x< -1.e-6).sum()),higher=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()