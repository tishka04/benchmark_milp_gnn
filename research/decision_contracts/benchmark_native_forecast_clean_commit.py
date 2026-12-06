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


def propose(c,q,y,mode):
    n,H=q[2][T].shape
    forecast=reserve_for_nonlocal(c.dyn,c.st,c.costs,mode=="storage")
    xa=np.zeros_like(q[2]);f=np.zeros_like(q[4])
    xa[O]=np.maximum(forecast,0.)
    xa[SL]=np.maximum(-forecast,0.)
    clean,_,_,_=route_service(xa,f,c.topology,c.costs,False)
    need=clean[SL]
    cap=c.st[:,TC,None]
    z=y.copy()
    # Do not flip isolated hours, where startup and ramp penalties can
    # erase a smooth electrical saving. Preserve the final exact decoder.
    guard=need<=np.minimum(.02*cap,5.)
    guard &= cap>1.e-6
    stable=guard & np.c_[guard[:,0],guard[:,:-1]] & np.c_[guard[:,1:],guard[:,-1]]
    root=int(c.topology[-1,0])
    stable[root]=False
    z[:,:,0]=np.where(stable & (q[2][U]>.5),-2.,z[:,:,0])
    # Derate only where physically routed supply covers at least half the
    # original thermal request; ramp checks remain in the physical decoder.
    pt=q[2][T]
    reduce=(pt>1.e-6)&(need<.5*pt)
    reduce[root]=False
    z[:,:,1]=np.where(reduce,np.minimum(z[:,:,1],(.60*pt+.40*need)/np.maximum(cap,1.e-6)-.70),z[:,:,1])
    return z,int(np.count_nonzero(stable & (q[2][U]>.5))),int(np.count_nonzero(reduce))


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
    arms=("control","clean","storage")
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
    for arm,base in (("clean","control"),("storage","control"),("storage","clean")):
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