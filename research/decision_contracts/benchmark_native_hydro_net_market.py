"""Sell otherwise spilled water without changing any terminal reservoir level."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_decoder import H,HS,HQ,HC,HE
from .benchmark_native_route_service_tree import clipmin


@njit(cache=True)
def move_water(x0,f0,m0,st,par,topo,mode,programmed):
    x,f,m=x0.copy(),f0.copy(),m0.copy()
    dt,market,water,limit=par[0],par[2],par[5],par[12]
    n,nh=x[H].shape
    slots=np.zeros(3)
    eps=1.e-7
    if limit<=eps or water-market<=eps:
        return x,f,m,slots
    parent=np.empty(n,np.int64);line=np.empty(n,np.int64)
    sign=np.empty(n);cap=np.empty(n)
    for k,p,l,sg,cp in topo:
        k=int(k);parent[k]=int(p);line[k]=int(l);sign[k]=sg;cap[k]=cp
    for h in range(nh):
        net=m[1,h]-m[0,h]
        if mode<3 and net < -eps:
            continue
        if limit-net<=eps:
            continue
        for k in range(n):
            room=min(limit-net,st[k,HC]-x[H,k,h])
            if st[k,HE]<=eps or room<=eps:
                continue
            j=k
            while room>eps and parent[j]>=0:
                room=min(room,cap[j]-sign[j]*f[line[j],h])
                j=parent[j]
            if room<=eps:
                continue
            # Find spills in increasing temporal radius, closest first.
            for off in range(2*nh-1):
                if room<=eps:
                    break
                t=h if off==0 else (h+(off+1)//2 if off%2 else h-off//2)
                if t<0 or t>=nh or (mode==0 and t!=h) or (mode==1 and t<h):
                    continue
                a=clipmin(room,x[HS,k,t],programmed)
                if a<=eps:
                    continue
                for j0 in range(min(t,h),max(t,h)):
                    margin=st[k,HE]-x[HQ,k,j0] if t<h else x[HQ,k,j0]
                    a=clipmin(a,max(0.,margin)/dt,programmed)
                if a<=eps:
                    continue
                x[H,k,h]+=a
                x[HS,k,t]-=a
                for j0 in range(min(t,h),max(t,h)):
                    x[HQ,k,j0]+=dt*a*(1. if t<h else -1.)
                j=k
                while parent[j]>=0:
                    f[line[j],h]+=sign[j]*a
                    j=parent[j]
                net+=a
                m[0,h]=max(0.,-net);m[1,h]=max(0.,net);m[2,h]=1. if net<0. else 0.
                slots[0 if t==h else (1 if t>h else 2)]+=a*dt
                room-=a
    return x,f,m,slots


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    modes=("same","advance","both","net_market","fixed_relu")
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            memo=b.PathCache()
            data,c,q=b.base_plan(net,recipes,rank,ck,r,memo)
            q=b.extend(c,q,14,memo)
            t,_,_=b.apply_tree(c,q,False)
            q,_,_=b.policy(c,q,memo(c,14),memo(c,4),"bridge",t)
            assert np.isclose(c.costs[1],-c.costs[2],rtol=0.,atol=1.e-9)
            model=b.d.build_uc_model(data)
            row=dict(r,control=b.validate(data,c,q,model,0.))
            times={a:[] for a in modes};plans={}
            for rep in range(5):
                for a in (modes if (i+rep)%2==0 else modes[::-1]):
                    t0=perf_counter()
                    x,f,m,v=move_water(q[2],q[4],q[5],c.st,c.costs,c.topology,
                                       min(modes.index(a),3),a=="fixed_relu")
                    gain=(c.costs[5]-c.costs[2])*sum(v)
                    plans[a]=((q[0]-gain,q[1],x,q[3],f,m),v)
                    times[a].append(perf_counter()-t0)
            for x,y in zip(plans["fixed_relu"][0][2:],plans["net_market"][0][2:]):
                assert np.allclose(x,y,atol=1.e-8,rtol=0.)
            for label,(w,v) in plans.items():
                assert np.array_equal(w[2][HQ,:,-1],q[2][HQ,:,-1])
                row[label]=dict(b.validate(data,c,w,model,median(times[label][1:])),hydro_shift_mwh=v.tolist())
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(a,round(row[a]["eur"]-row["control"]["eur"])) for a in modes],flush=True)
    summ=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("control",*modes)))
    for a,b0 in (("same","control"),("advance","same"),("both","advance"),("net_market","both"),("net_market","control"),("fixed_relu","net_market")):
        m=summ[a+"__"+b0]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            v=np.array([r[a][k]-r[b0][k] for r in rows])
            m[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    summ["spill_offsets_mwh"]={a:np.sum([r[a]["hydro_shift_mwh"] for r in rows],axis=0).tolist() for a in modes}
    (opt.out/"summary.json").write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)


if __name__=="__main__":
    main()