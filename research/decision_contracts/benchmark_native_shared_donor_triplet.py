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
from .benchmark_native_shutdown_storage_bridge import direct_prefix
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_decoder import T,U,V,SL,TC,TM,TR,TS,TD,TF,TK,TP,TU
from .benchmark_native_topology_cache import PathCache
from .benchmark_native_stacked_early_anchor_guard import dominates

EPS=1.e-7


@njit(cache=True)
def scan(caps,x,f,rr,ix,root):
    """Offer two fossil recipients and a shared standby donor in one block."""
    n,nt=x[T].shape
    out=[]
    # Stable 2-4 link neighborhoods; room and minimum checks are estimates
    # here, exact actions share the same updated flows below.
    for j in range(n):
        if j==root or caps[j,TC]<=EPS or not np.any(x[U,j]<.5):continue
        connected=[]
        for k in range(n):
            if k in (j,root) or not np.any(x[U,k]>.5):continue
            for ri in ix[k]:
                if ri<0:break
                if int(rr[ri,0,0])==j:
                    connected.append((k,ri))
                    break
        for ip in range(len(connected)):
            k,rk=connected[ip]
            for iq in range(ip):
                m,rm=connected[iq]
                for w in (3,6,12):
                    for l in range(nt-w+1):
                        h=l+w
                        if (np.max(x[U,j,l:h])>.5 or np.min(x[U,k,l:h])<.5 or np.min(x[U,m,l:h])<.5):continue
                        pk=caps[k,TP] if l==0 else x[T,k,l-1]
                        pm=caps[m,TP] if l==0 else x[T,m,l-1]
                        if pk>caps[k,TD]+EPS or pm>caps[m,TD]+EPS:continue
                        if h<nt and (x[T,k,h]>caps[k,TS]+EPS or x[T,m,h]>caps[m,TS]+EPS):continue
                        raw=0.; feasible=True
                        for t in range(l,h):
                            need=x[T,k,t]+x[T,m,t]
                            if need<caps[j,TM]-EPS:
                                feasible=False
                                break
                            local=room_path(f,rr[rk],t)+room_path(f,rr[rm],t)
                            if need>2.*min(caps[j,TC],local)+EPS:
                                feasible=False
                                break
                            raw+=x[T,k,t]*caps[k,TF]+x[T,m,t]*caps[m,TF]-caps[j,TF]*min(caps[j,TC],need)
                        if feasible and raw>0.:
                            out.append((-raw,j,k,m,l,h,rk,rm))
    return out


@njit(cache=True)
def add_shared(x,f,st,par,rr,j,k,m,l,h,rk,rm,close_ramps):
    # Both direct shutdowns have already updated renewable allocation on
    # the same state. Keep j's two shipments on one shared path ledger.
    nt=x.shape[2];s=st[j];dt=par[0]
    prev=s[TP] if l==0 else x[T,j,l-1]
    on=s[TU] if l==0 else x[U,j,l-1]
    mw=0.
    for t in range(l,h):
        a,b=x[SL,k,t],x[SL,m,t]
        total=a+b
        if total<s[TM]-EPS or total>s[TC]+EPS or total<=EPS:
            return False,0.,0.
        if on>.5 and abs(total-prev)>s[TR]+EPS:
            return False,0.,0.
        if on<.5 and total>s[TS]+EPS:
            return False,0.,0.
        if a>room_path(f,rr[rk],t)+EPS:
            return False,0.,0.
        send_path(f,rr[rk],t,a)
        if b>room_path(f,rr[rm],t)+EPS:
            return False,0.,0.
        send_path(f,rr[rm],t,b)
        x[T,j,t]=total
        x[U,j,t]=1.
        x[V,j,t]=1.-on
        x[SL,k,t]=0.;x[SL,m,t]=0.
        prev,on=total,1.
        mw+=total*dt
    nxt=x[U,j,h] if h<nt else 0.
    if h<nt:
        if nxt>.5 and abs(x[T,j,h]-prev)>s[TR]+EPS:
            return False,0.,0.
        if nxt<.5 and prev>s[TD]+EPS:
            return False,0.,0.
        x[V,j,h]=0.
    # An off interval embedded between on intervals can merge starts.
    first_on=s[TU] if l==0 else x[U,j,l-1]
    return True,mw*s[TF]+s[TK]*(1.-first_on-nxt),mw


def attempt(c,p,arm,offer,rd,near):
    _,j,k,m,l,h,rk,rm=offer
    ok,x,f,g,need1=direct_prefix(p[2],p[4],c.st,c.costs,*rd,k,l,h)
    if not ok:return p,0.
    miss=x[SL,k].copy()
    ok,x,f,d,need2=direct_prefix(x,f,c.st,c.costs,*rd,m,l,h)
    if not ok:return p,0.
    x[SL,k]=miss
    if arm=="pair_clean":
        if max(need1,need2)>EPS:return p,0.
        premium=0.;mw=0.
    else:
        if max(need1,need2)<=EPS:return p,0.
        ok,premium,mw=add_shared(x,f,c.st,c.costs,near,j,k,m,l,h,rk,rm,True)
        if not ok:return p,0.
    if x[T].sum()>p[2][T].sum()+EPS or g+d-premium<=EPS:return p,0.
    x[SL]=p[2][SL]
    return (p[0]-g-d+premium,p[1],x,p[3],f,p[5]),mw


def execute(net,recipes,rank,ck,r,arm):
    data,c,q,bm,_,_,_,act=build(net,recipes,rank,ck,r,[],CAP)
    chosen=q
    count=0;volume=0.;checks=0
    if arm!="control":
        cache=PathCache()
        near,ix=cache(c,4)
        rd=cache(c,14)
        opts=sorted(scan(c.st,q[2],q[4],near,ix,int(c.topology[-1,0])))
        for option in opts[:CAP]:
            cp,vol=attempt(c,q,arm,option,rd,near)
            checks+=1
            if cp[0]<chosen[0]-EPS:
                cm=a.d.metrics(c,cp,0.)
                if dominates(cp,cm,q,bm):
                    chosen=cp;count=1;volume=vol
    score=a.verify(data,c,chosen)
    digest=hashlib.sha256()
    for comp in chosen[2:]:digest.update(comp.tobytes())
    return dict(score,forecast_shutdown=checks,forecast_derate=volume,realized_moves=count,actions=act,plan=digest.hexdigest())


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
    arms=("control","pair_clean","triplet")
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
    for arm,base in (("pair_clean","control"),("triplet","control"),("triplet","pair_clean")):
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