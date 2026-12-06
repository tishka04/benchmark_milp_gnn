"""Safe hourly delivery rejections for forecast commitment masks on native trees."""
import argparse,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch

from .benchmark_native_feedback_commit import build,a,CAP
from .benchmark_native_forecast_clean_commit import propose
from .benchmark_native_decoder import D,S,W,R,L,TC,TM,TR,TS,TD,TP,TU,NC,BP,BE,BI,BR,BL,PP,PE,PI,PR,PL,HC,DR,U,T,SL

EPS=1.e-6

@njit(cache=True)
def unit_upper(st,u):
    n,H=u.shape
    p=np.zeros_like(u)
    fails=0
    for z in range(n):
        old=st[z,TP]
        before=st[z,TU]>.5
        for h in range(H):
            if u[z,h]>.5:
                p[z,h]=min(st[z,TC],old+st[z,TR] if before else st[z,TS])
            before=u[z,h]>.5
            old=p[z,h]
        for h in range(H-2,-1,-1):
            if u[z,h]>.5:
                p[z,h]=min(p[z,h],p[z,h+1]+st[z,TR] if u[z,h+1]>.5 else st[z,TD])
        if st[z,TU]>.5 and ((u[z,0]<.5 and st[z,TP]>st[z,TD]+EPS) or
                            (u[z,0]>.5 and p[z,0]<st[z,TP]-st[z,TR]-EPS)):
            fails+=1
        for h in range(H):
            if p[z,h]<st[z,TM]*u[z,h]-EPS:fails+=1
    return p,fails


@njit(cache=True)
def storage_upper(s,par,H,p,e,i,r,final,pc,pd):
    dt=par[0]
    b=np.zeros((len(s),H))
    for z in range(len(s)):
        power,energy,start,keep,last=s[z,p],s[z,e],s[z,i],s[z,r],s[z,final]
        if min(power,energy)<=0.:continue
        gain=pc*power*dt
        future=np.empty(H)
        future[-1]=last
        for h in range(H-2,-1,-1):
            future[h]=max(0.,(future[h+1]-gain)/keep) if keep>0. else 0.
        prior=start
        for h in range(H):
            b[z,h]=min(power,max(0.,(keep*prior-future[h])*pd/dt))
            prior=min(energy,keep*prior+gain)
    return b


@njit(cache=True)
def worst_residual(upper,topo):
    # Overgeneration disposal is unbounded, so lower net injection is
    # unbounded below. This is the upper endpoint of the interval sweep.
    x=upper.copy()
    bad=np.zeros(x.shape[1])
    for edge in topo:
        z,parent,_,_,cap=edge
        z,parent=int(z),int(parent)
        for h in range(x.shape[1]):
            if x[z,h]<-cap-EPS:
                bad[h]=max(bad[h],-cap-x[z,h])
            if parent>=0:
                x[parent,h]+=min(cap,x[z,h])
    return bad


def screen(c,u,ens,tight):
    st=c.st;dy=c.dyn;H=u.shape[1]
    if tight:
        pt,thermal_bad=unit_upper(st,u)
        b=storage_upper(st,c.costs,H,BP,BE,BI,BR,BL,c.costs[7],c.costs[8])
        p=storage_upper(st,c.costs,H,PP,PE,PI,PR,PL,c.costs[9],c.costs[10])
        limit=dy[:,:,L]
        dr=np.empty_like(limit)
        dr[:,-1]=0.
        # No same-hour recovery for an active shift. Entire later recovery
        # can optimistically be assigned to this hour in isolation.
        after=np.cumsum(limit[:,::-1],axis=1)[:,::-1]
        dr[:,:-1]=np.minimum(limit[:,:-1],after[:,1:]*c.costs[11])
    else:
        pt=st[:,TC,None]*u
        b=st[:,BP,None];p=st[:,PP,None]
        dr=dy[:,:,L]
        thermal_bad=0
    upper=pt+b+p+dr+st[:,NC,None]+st[:,HC,None]+dy[:,:,S]+dy[:,:,W]+dy[:,:,R]+ens-dy[:,:,D]
    cut=worst_residual(upper,c.topology)
    return int(np.count_nonzero(cut>EPS)),float(cut.max()),thermal_bad


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","known","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    rows=[]
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    items=json.loads(opt.cohort.read_bytes())["test"]
    assert len({r["scenario_id"] for r in items})==24
    for it in items:
        uid=it["scenario_id"];dst=opt.out/(uid+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        r=dict(file=it["path"],uuid=uid)
        _,c,base,*_=build(net,recipes,rank,ck,r,[],CAP)
        _,c0,q,y,tr=a.d.base(net,it)
        assert np.array_equal(c.topology,c0.topology)
        base_service=base[2][SL]
        nominal=base[2][U]
        maxpt,_=unit_upper(c.st,nominal)
        assert np.max(base[2][T]-maxpt)<1.e-5
        assert screen(c,nominal,base_service,True)==(0,0.,0)
        ref=json.loads((opt.known/(uid+".json")).read_bytes())
        ans={}
        for arm in ("clean","storage"):
            z,*_=propose(c,q,y,arm)
            u=a.d.dispatch(c,z)[2][U]
            ts=[]
            for _ in range(5):
                t=perf_counter()
                rec=screen(c,u,base_service,True)
                ts.append(perf_counter()-t)
            plain=screen(c,u,base_service,False)
            assert rec[0]>=plain[0]
            ans[arm]=dict(plain=plain,screen=rec,ms=median(ts[1:])*1000,
                          final_ens_delta=ref[arm]["ens"]-ref["control"]["ens"],
                          final_eur_delta=ref[arm]["eur"]-ref["control"]["eur"])
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(ans));tmp.replace(dst)
        rows.append(ans)
    result={}
    for arm in ("clean","storage"):
        r=[w[arm] for w in rows]
        result[arm]=dict(n=len(r),screen_reject=sum(bool(x["screen"][0] or x["screen"][2]) for x in r),
                        plain_reject=sum(bool(x["plain"][0] or x["plain"][2]) for x in r),
                        ens_regress=sum(x["final_ens_delta"]>EPS for x in r),
                        cost_regress=sum(x["final_eur_delta"]>EPS for x in r),
                        ens_regress_rejected=sum(x["final_ens_delta"]>EPS and bool(x["screen"][0] or x["screen"][2]) for x in r),
                        cost_regress_rejected=sum(x["final_eur_delta"]>EPS and bool(x["screen"][0] or x["screen"][2]) for x in r),
                        median_bad_hours=median(x["screen"][0] for x in r),median_screen_ms=median(x["ms"] for x in r))
    (opt.out/"summary.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)

if __name__=="__main__":
    main()
