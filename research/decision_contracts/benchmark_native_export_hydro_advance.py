"""Advance reservoir output and replace the water from later spill."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_bridge_dr as dr
from .benchmark_native_decoder import O,WI,WW,SO,SW,H,HS,HQ,HC,SL,T,U

EPS=1.e-9

@njit(cache=True)
def source_limit(q,st,k,h,channel):
    if channel==HS:
        return max(0.,min(q[HS,k,h],st[k,HC]-q[H,k,h]))
    return max(0.,q[channel,k,h])

@njit(cache=True)
def export_day(x,f0,market0,topo,st,par,hydro):
    q,f,m=x.copy(),f0.copy(),market0.copy()
    dt,price,cap_market=par[0],par[2],par[12]
    n,H0=q.shape[1],q.shape[2]
    node=np.empty(n,np.int64);parent=np.empty(n,np.int64);line=np.empty(n,np.int64)
    sign=np.empty(n);cap=np.empty(n)
    for i in range(n):
        k,p,l,sg,cp=topo[i];k=int(k)
        node[i]=k;parent[k]=int(p);line[k]=int(l);sign[k]=sg;cap[k]=cp
    root=node[n-1]
    assert parent[root]<0
    channels=(O,WW,SW,HS)
    cost=np.array([par[6],par[4],par[4],par[5]])
    sort=np.argsort(-cost)
    raw=0.;reach=0.;bound=0.;in_market_hours=0.;market_limit_loss=0.
    gain=0.;moved=0.;water=0.
    for h in range(H0):
        local=np.zeros(n)
        for k in range(n):
            for j in range(4):
                if (hydro or channels[j]!=HS) and cost[j]-price>EPS:
                    local[k]+=source_limit(q,st,k,h,channels[j])
        aggregate=local.sum()
        raw+=aggregate*dt
        for i in range(n-1):
            k=node[i]
            local[parent[k]]+=min(local[k],max(0.,cap[k]-sign[k]*f[line[k],h]))
        reachable=local[root]
        reach+=reachable*dt
        if m[0,h]>EPS:
            in_market_hours+=reachable*dt
            continue
        available=max(0.,cap_market-m[1,h])
        market_limit_loss+=dt*max(0.,reachable-available)
        bound+=dt*min(available,reachable)
        for j in sort:
            channel=channels[j]
            if (channel==HS and not hydro) or cost[j]-price<=EPS:
                continue
            for i in range(n-1,-1,-1):
                k=node[i]
                v=min(available,source_limit(q,st,k,h,channel))
                if v<=EPS:
                    continue
                z=k
                while v>EPS and parent[z]>=0:
                    v=min(v,max(0.,cap[z]-sign[z]*f[line[z],h]))
                    z=parent[z]
                if v<=EPS:
                    continue
                q[channel,k,h]-=v
                if channel==WW:
                    q[WI,k,h]+=v
                elif channel==SW:
                    q[SO,k,h]+=v
                elif channel==HS:
                    q[H,k,h]+=v
                    water+=dt*v
                z=k
                while parent[z]>=0:
                    f[line[z],h]+=sign[z]*v
                    z=parent[z]
                m[1,h]+=v;m[2,h]=0.;available-=v
                gain+=dt*v*(cost[j]-price);moved+=dt*v
    return q,f,m,gain,np.array([raw,reach,bound,moved,water,in_market_hours,market_limit_loss])

@njit(cache=True)
def advance_hydro(q0,f0,m0,st,par,topo):
    q,f,m=q0.copy(),f0.copy(),m0.copy()
    dt,price,spill,limit=par[0],par[2],par[5],par[12]
    n,nt=q.shape[1],q.shape[2]
    parent=np.empty(n,np.int64);line=np.empty(n,np.int64)
    sign=np.empty(n);cap=np.empty(n)
    for k,p,l,sg,cp in topo:
        k=int(k);parent[k]=int(p);line[k]=int(l);sign[k]=sg;cap[k]=cp
    moved=0.
    gain=0.
    if spill-price<=EPS:
        return q,f,m,gain,moved
    for early in range(nt-1):
        if m[0,early]>EPS:
            continue
        left=limit-m[1,early]
        if left<=EPS:
            continue
        for k in range(n):
            room=min(left,st[k,HC]-q[H,k,early],max(0.,q[HQ,k,early])/dt)
            j=k
            while room>EPS and parent[j]>=0:
                room=min(room,cap[j]-sign[j]*f[line[j],early])
                j=parent[j]
            if room<=EPS:
                continue
            for late in range(early+1,nt):
                room=min(room,max(0.,q[HQ,k,late-1])/dt)
                if room<=EPS:
                    break
                x=min(room,q[HS,k,late])
                if x<=EPS:
                    continue
                q[H,k,early]+=x
                q[HS,k,late]-=x
                for h in range(early,late):
                    q[HQ,k,h]-=dt*x
                j=k
                while parent[j]>=0:
                    f[line[j],early]+=sign[j]*x
                    j=parent[j]
                m[1,early]+=x;m[2,early]=0.
                moved+=dt*x;gain+=dt*x*(spill-price)
                left-=x;room-=x
            if left<=EPS:
                break
    return q,f,m,gain,moved
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=s.plan(net,recipes,rank,ck,r,"mixed");q,*_=s.apply(c,q,"cover",128)
        q,*_=dr.combined(c,q,32)
        builder=d.build_uc_model(data)
        rec=dict(r,base=dict(d.metrics(c,q,0.),audit=d.audit_physical(data,q,model=builder)))
        for arm in (("same_hour","advanced") if i%2==0 else ("advanced","same_hour")):
            ts=[]
            for _ in range(4):
                t=perf_counter()
                x,f,m,g,vol=export_day(q[2],q[4],q[5],c.topology,c.st,c.costs,True)
                extra=0.
                if arm=="advanced":
                    x,f,m,extra_gain,extra=advance_hydro(x,f,m,c.st,c.costs,c.topology)
                    g+=extra_gain
                ts.append(perf_counter()-t)
            assert np.array_equal(x[[SL,T,U]],q[2][[SL,T,U]])
            assert np.array_equal(x[HQ,:,-1],q[2][HQ,:,-1])
            assert np.array_equal(m[0],q[5][0]) and abs(vol[2]-vol[3])<1.e-4
            z=(q[0]-g,q[1],x,q[3],f,m)
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),audit=d.audit_physical(data,z,model=builder),advanced_mwh=float(extra),
                          **dict(zip(("unused","tree_reachable","usable_bound","moved","water",
                                      "blocked_by_import_mode","blocked_by_market"),map(float,vol))))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,[(a,round(rec[a]["moved"]),round(rec[a]["eur"]-rec["base"]["eur"]))
                   for a in ("same_hour","advanced")],flush=True)
    rep=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("base","same_hour","advanced")))
    for a,b in (("same_hour","base"),("advanced","base"),("advanced","same_hour")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_exports"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                                    wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    for a in ("same_hour","advanced"):
        rep[a]= {k:float(np.median([r[a][k] for r in rows])) for k in ("unused","tree_reachable",
                  "usable_bound","moved","water","blocked_by_import_mode","blocked_by_market","advanced_mwh")}
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
