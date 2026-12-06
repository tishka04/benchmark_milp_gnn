"""Test upstream thermal proposals against the complete storage-aware hybrid."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
from numba import njit
from .benchmark_native_feedback_commit import build,a,CAP
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_coordinate import tb,nb
from .benchmark_native_decoder import T,N,H,HQ,HE,HC,TF,NK,NC,SL,U
from .benchmark_native_topology_cache import PathCache
from .benchmark_native_hydro_retime import move

EPS=.05


@njit(cache=True)
def relay(q0,f0,st,par,rr,ix,reverse):
    q,f=q0.copy(),f0.copy()
    dt=par[0]; n,nt=q[T].shape
    g, v, transactions=0.,0.,0
    for k in np.argsort(st[:,TF])[::-1]:
        if not np.any(q[T,k]>EPS):
            continue
        for to in range(nt):
            lo,_=tb(q,st,k,to)
            if q[T,k,to]-lo<EPS:
                continue
            for ri in ix[k]:
                if ri<0:break
                dest=rr[ri];h=int(dest[0,0])
                if st[h,HC]-q[H,h,to]<EPS or st[h,HE]<EPS:continue
                room=min(st[h,HC]-q[H,h,to],q[T,k,to]-lo,room_path(f,dest,to))
                if room<EPS:continue
                for old in range(nt):
                    if old==to or (old>to and not reverse) or q[H,h,old]<EPS:continue
                    avail=min(room,q[H,h,old])
                    if old<to:
                        for t in range(old,to):
                            avail=min(avail,(st[h,HE]-q[HQ,h,t])/dt)
                    else:
                        for t in range(to,old):
                            avail=min(avail,q[HQ,h,t]/dt)
                    if avail<EPS:continue
                    for sid in ix[h]:
                        if sid<0 or avail<EPS:break
                        src=rr[sid];j=int(src[0,0])
                        spread=st[k,TF]-st[j,NK]
                        if st[j,NC]-q[N,j,old]<EPS or spread<=0.:continue
                        _,hi=nb(q,st,j,old)
                        w=min(avail,hi-q[N,j,old],room_path(f,src,old))
                        if w<EPS:continue
                        q[N,j,old]+=w
                        q[H,h,old]-=w
                        q[H,h,to]+=w
                        q[T,k,to]-=w
                        for t in range(min(old,to),max(old,to)):
                            q[HQ,h,t]+=dt*w*(1. if old<to else -1.)
                        send_path(f,src,old,w)
                        send_path(f,dest,to,w)
                        g+=dt*w*spread
                        v+=dt*w
                        transactions+=1
                        avail-=w;room-=w
                    if room<EPS:break
                lo,_=tb(q,st,k,to)
                if q[T,k,to]-lo<EPS:break
    return q,f,g,v,transactions


def execute(net,recipes,rank,ck,r,arm):
    data,c,q,_,_,_,_,act=build(net,recipes,rank,ck,r,[],CAP)
    if arm!="control":
        rr,ix=PathCache()(c,14)
        x,f,g,v,m=move(q[2],q[4],c.st,c.costs,rr,ix,True)
        if arm=="relay":
            x,f,k,kvol,km=relay(x,f,c.st,c.costs,rr,ix,True)
        else:k,kvol,km=0.,0.,0
        assert np.array_equal(x[SL],q[2][SL]) and np.array_equal(x[U],q[2][U])
        assert np.array_equal(x[HQ,:,-1],q[2][HQ,:,-1])
        q=q[0]-g-k,q[1],x,q[3],f,q[5]
    else:m,v,kvol,km=0,0.,0.,0
    score=a.verify(data,c,q)
    digest=hashlib.sha256()
    for comp in q[2:]:digest.update(comp.tobytes())
    return dict(score,forecast_shutdown=float(kvol),forecast_derate=int(km),realized_moves=int(m),water_retimed=float(v),
                actions=act,plan=digest.hexdigest())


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
    arms=("control","retime","relay")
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
    for arm,base in (("retime","control"),("relay","control"),("relay","retime")):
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