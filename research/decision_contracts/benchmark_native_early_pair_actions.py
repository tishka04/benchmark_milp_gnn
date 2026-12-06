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
from . import benchmark_native_joint_queue_salvage as e
from . import benchmark_native_service as service
from .benchmark_native_spill_tree import tree,graph_layer
from .benchmark_native_route_service_tree import route_service
from .benchmark_native_decoder import SL

a=e.a
CAP=e.CAP


from numba import njit
from .benchmark_native_decoder import T,U,N,TF,TM,NK,NC
from .benchmark_native_joint_nuclear_pair import shift_profile
from .benchmark_native_commit_route import send_path
from .benchmark_native_topology_cache import PathCache
from .forensic_native_decoder_roundtrip import inverse


@njit(cache=True)
def offers(x,f,st,rr,ix):
    n,H=x[T].shape
    out=[]
    for k in range(n):
        if np.max(x[T,k]-st[k,TM]*x[U,k])<=1.e-6:continue
        for ri in ix[k]:
            if ri<0:break
            j=int(rr[ri,0,0]);spread=st[k,TF]-st[j,NK]
            if st[j,NC]-np.min(x[N,j])<=1.e-6 or spread<=1.e-6:continue
            vol=shift_profile(x,f,st,k,j,rr[ri],True,True)
            if np.sum(vol)>1.e-6:
                out.append((float(ri),float(k),float(j),np.sum(vol)*spread))
    return out


def pair(c,p,rr,ri,k,j):
    x,f=p[2].copy(),p[4].copy()
    vol=shift_profile(x,f,c.st,k,j,rr[ri],True,True)
    x[T,k]-=vol
    x[N,j]+=vol
    for h,v in enumerate(vol):
        if v>1.e-9:send_path(f,rr[ri],h,v)
    gain=(c.st[k,TF]-c.st[j,NK])*c.costs[0]*np.sum(vol)
    return p[0]-gain,p[1],x,p[3],f,p[5]


@contextmanager
def ranked(mode):
    old=service.step
    examined=[0,0]
    cache=PathCache()
    if mode!="control":
        def step(c,y,p,edits,order,k,strict=False):
            topology=tree(c.topology)
            def adjusted(q):
                x,f=q[2].copy(),q[4].copy()
                moved=graph_layer(x,f,*topology,True)
                obj=q[0]-(c.costs[6]-c.costs[4])*moved*c.costs[0]
                return (obj,q[1],x,q[3],f,q[5])
            base=adjusted(p)
            chosen=(y,p)
            best=base[0]
            paths=None
            duo=[]
            room=k
            if mode=="paired":
                paths,ix=cache(c,4)
                duo=sorted(offers(p[2],p[4],c.st,paths,ix),key=lambda d:(-d[-1],*d[:3]))[:k//2]
                room-=len(duo)
            for i in order[:room]:
                z=service.apply(y,edits[i]);q=service.dispatch(c,z)
                score=adjusted(q)
                examined[0]+=1
                if service.safe(base,score,strict) and score[0]<best:
                    best=score[0]
                    chosen=(z,q)
            for ri,src,dst,_ in duo:
                q=pair(c,p,paths,int(ri),int(src),int(dst))
                score=adjusted(q)
                examined[0]+=1
                if service.safe(base,score,strict) and score[0]<best:
                    best=score[0]
                    chosen=(None,q)
            if chosen[0] is None:
                examined[1]+=1
                chosen=(inverse(c,chosen[1]),chosen[1])
            return chosen[0],chosen[1],min(room,len(order))+len(duo)
        service.step=step
    try:
        yield examined
    finally:
        service.step=old


def execute(net,recipes,rank,ck,r,arm):
    with ranked(arm) as exams:
        ans=e.execute(net,recipes,rank,ck,r,"salvage")
    return dict(ans,forecast_shutdown=exams[0],forecast_derate=exams[1])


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
    arms=("control","recut","paired")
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
    for arm,base in (("recut","control"),("paired","control"),("paired","recut")):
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