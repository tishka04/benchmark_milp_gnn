"""Finite-state whole-day fossil reconfiguration using only verified unused supply."""
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch

from .benchmark_native_feedback_commit import build,a,CAP
from .benchmark_native_ramp_envelope import route_deltas
from .benchmark_native_shutdown_cover import renewable_cover,prepare
from .benchmark_native_decoder import T,U,V,SL,Q,PQ,DB,TC,TM,TR,TS,TD,TF,TK,TP,TU

EPS=1.e-7


@njit(cache=True)
def trajectory(old,u,capacity,s,dt,changes):
    """Minimize fuel/start cost over explicit MW states, not relaxed statuses."""
    H=len(old)
    L=13
    states=np.full((H,L),-1.)
    loss=np.full((H,L),np.inf)
    before=np.full((H,L),-1)
    for h in range(H):
        states[h,0]=old[h]
        minimum=max(s[TM],old[h]-capacity[h])
        if u[h]>.5 and minimum<=old[h]+EPS:
            for j in range(1,L-1):
                states[h,j]=minimum+(old[h]-minimum)*(j-1)/(L-3)
            if changes and capacity[h]>=old[h]-EPS:
                states[h,L-1]=0.
        for j in range(L):
            p=states[h,j]
            if p<0.:continue
            on=p>EPS if j!=0 else u[h]>.5
            stage=dt*s[TF]*p
            for i in range(1 if h==0 else L):
                prev=s[TP] if h==0 else states[h-1,i]
                if prev<0.:continue
                was=(s[TU]>.5) if h==0 else (prev>EPS if i!=0 else u[h-1]>.5)
                if on and was and abs(prev-p)>s[TR]+EPS:continue
                if on and not was and p>s[TS]+EPS:continue
                if not on and was and prev>s[TD]+EPS:continue
                earlier=0. if h==0 else loss[h-1,i]
                val=earlier+stage+(s[TK] if on and not was else 0.)
                if val<loss[h,j]-1.e-10:
                    loss[h,j]=val
                    before[h,j]=i
    j=np.argmin(loss[-1])
    if not np.isfinite(loss[-1,j]):
        return old.copy(),u.copy()
    p=old.copy()
    mask=u.copy()
    for h in range(H-1,-1,-1):
        p[h]=states[h,j]
        if j!=0:mask[h]=p[h]>EPS
        j=before[h,j]
    return p,mask


def correction(c,q,paths,units,changes):
    x,f=q[2],q[4]
    cost=q[0]
    moved=off=rejected=0
    for k in units:
        # Consumption of a shared clean source by any prior correction must
        # lower subsequent coverage. Evaluate again on the current state.
        coverage=renewable_cover(x,f,c.topology)[k]
        target,mask=trajectory(x[T,k],x[U,k],coverage,c.st[k],c.costs[0],changes)
        off_now=int(np.count_nonzero(x[U,k]>.5)-np.count_nonzero(mask>.5))
        if np.max(x[T,k]-target)<=EPS:continue
        prev=np.r_[c.st[k,TU]>.5,mask[:-1]>.5]
        start=(mask>.5)&~prev
        ux,uf=x.copy(),f.copy()
        ok,gain=route_deltas(ux,uf,c.st,c.costs,*paths,k,-1,-1,target)
        if not ok:
            rejected+=1;continue
        gain+=c.st[k,TK]*(np.sum(x[V,k])-np.sum(start))
        if gain<=EPS:continue
        ux[U,k]=mask
        ux[V,k]=start
        x,f=ux,uf
        cost-=gain
        moved+=1
        off+=off_now
    return (cost,q[1],x,q[3],f,q[5]),dict(probed=len(units),changed_units=moved,off_hours=off,path_rejections=rejected)


def run(net,recipes,rank,ck,r,arm,budget):
    data,c,q,bm,*_=build(net,recipes,rank,ck,r,[],CAP)
    if arm=="base":
        return dict(a.verify(data,c,q),probed=0,changed_units=0,off_hours=0,path_rejections=0)
    coverage=renewable_cover(q[2],q[4],c.topology)
    z=q[2][T]
    merit=(np.minimum(z,coverage)*(c.st[:,TF,None]+max(0.,c.costs[4]))).sum(axis=1)
    units=[int(k) for k in np.argsort(-merit,kind="stable") if merit[k]>EPS][:budget]
    ans,extra=correction(c,q,prepare(c,14),units,arm=="discrete")
    for idx in (Q,PQ,DB,SL):assert np.array_equal(ans[2][idx],q[2][idx])
    if arm=="continuous":assert np.array_equal(ans[2][U],q[2][U])
    result=a.verify(data,c,ans)
    assert result["eur"]<=bm["eur"]+1.e-5 and result["direct_co2_t"]<=bm["direct_co2_t"]+1.e-5
    return dict(result,**extra)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--budget",type=int,default=16)
    p.add_argument("--repeats",type=int,default=3)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    records=json.loads(opt.cohort.read_bytes())["test"]
    arms=("base","continuous","discrete")
    ids=[r["scenario_id"] for r in records]
    assert len(set(ids))==len(ids)==24
    protocol=dict(ids=ids,script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  budget=opt.budget,repeats=opt.repeats,checkpoint_sha256=hashlib.sha256(opt.checkpoint.read_bytes()).hexdigest())
    fn=opt.out/"protocol.json"
    if fn.exists():assert json.loads(fn.read_bytes())==protocol
    else:fn.write_text(json.dumps(protocol))
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,it in enumerate(records):
        uid=it["scenario_id"]
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            r=dict(file=it["path"],uuid=uid)
            row={};times={arm:[] for arm in arms}
            for h in range(opt.repeats):
                j=(i+h)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter()
                    row[arm]=run(net,recipes,rank,ck,r,arm,opt.budget)
                    times[arm].append(perf_counter()-t)
            for arm in arms:row[arm]["seconds"]=median(times[arm][1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["base"]["eur"]),row[k]["off_hours"]) for k in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("continuous","base"),("discrete","base"),("discrete","continuous")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","probed","off_hours","path_rejections"):
            x=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),total=float(x.sum()),
                      lower=int((x< -1.e-6).sum()),higher=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()
