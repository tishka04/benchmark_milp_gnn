"""Advance turbine release to a shortage, replacing its later electric output."""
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
from .benchmark_native_anchor_credit_uprate import apply
from .benchmark_native_decoder import H,HQ,HE,HC,SL,O,WW,SW,WI,SO,N,NK
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_export_nuclear import nuclear_headroom
from .benchmark_native_signal_portfolio import guard


@njit(cache=True)
def advance(x0,f0,st,par,rr,ix,nuclear,programmed):
    x,f=x0.copy(),f0.copy()
    dt,voll,spill,over=par[0],par[3],par[4],par[6]
    nz,nt=x[SL].shape
    g,served,moves=0.,0.,0
    eps=.03
    for t in range(nt-1):
        for k in range(nz):
            if x[SL,k,t]<eps:continue
            for rid in ix[k]:
                if rid<0 or x[SL,k,t]<eps:break
                p=rr[rid];z=int(p[0,0])
                room=room_path(f,p,t)
                if st[z,HE]<eps or room<eps:continue
                for late in range(t+1,nt):
                    cap=min(room,x[SL,k,t],st[z,HC]-x[H,z,t],x[H,z,late])
                    if cap<eps:continue
                    for h in range(t,late):cap=min(cap,max(0.,x[HQ,z,h])/dt)
                    if cap<eps:continue
                    for sid in ix[z]:
                        if sid<0 or cap<eps:break
                        q=rr[sid];j=int(q[0,0]);room2=room_path(f,q,late)
                        if room2<eps:continue
                        for src in (O,WW,SW,N):
                            if src==N and not nuclear:continue
                            available=nuclear_headroom(x,st,j,late) if src==N else x[src,j,late]
                            amount=b.clipmin(cap,max(0.,min(room2,available)),programmed)
                            margin=voll+(-st[j,NK] if src==N else (over if src==O else spill))
                            if amount<eps or margin<=0.:continue
                            x[H,z,t]+=amount;x[H,z,late]-=amount;x[SL,k,t]-=amount
                            x[src,j,late]+=amount if src==N else -amount
                            if src==WW:x[WI,j,late]+=amount
                            if src==SW:x[SO,j,late]+=amount
                            for h in range(t,late):x[HQ,z,h]-=dt*amount
                            send_path(f,p,t,amount);send_path(f,q,late,amount)
                            room-=amount;room2-=amount;cap-=amount
                            served+=dt*amount;g+=dt*margin*amount;moves+=1
                            if cap<eps:break
    return x,f,g,served,moves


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
    arms=("surplus_only","with_nuclear","fixed_relu")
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
            q=apply(c,q,"either")[0]
            rr,ix=memo(c,14)
            model=b.d.build_uc_model(data)
            row=dict(r,control=b.validate(data,c,q,model,0.))
            times={m:[] for m in arms};out={}
            for rep in range(5):
                for m in (arms if (i+rep)%2==0 else arms[::-1]):
                    t0=perf_counter()
                    x,f,g,v,k=advance(q[2],q[4],c.st,c.costs,rr,ix,m!="surplus_only",m=="fixed_relu")
                    w=(q[0]-g,q[1]-v,x,q[3],f,q[5])
                    times[m].append(perf_counter()-t0)
                    assert guard(c,q,w,True) and np.array_equal(x[HQ,:,-1],q[2][HQ,:,-1])
                    out[m]=(w,v,k)
            for x,y in zip(out["with_nuclear"][0][2:],out["fixed_relu"][0][2:]):
                assert np.allclose(x,y,atol=1.e-8,rtol=0.)
            for m,(w,v,k) in out.items():
                row[m]=dict(b.validate(data,c,w,model,median(times[m][1:])),moves=int(k),served=float(v))
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(m,round(row[m]["served"],3),round(row[m]["eur"]-row["control"]["eur"])) for m in arms],flush=True)
    s=dict(n=len(rows),max_audit=max(r[m]["audit"] for r in rows for m in ("control",*arms)))
    for m,b0 in (("surplus_only","control"),("with_nuclear","control"),("with_nuclear","surplus_only"),("fixed_relu","with_nuclear")):
        rr=s[m+"__"+b0]={}
        for k in ("eur","eur_excl_ens","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            v=np.array([r[m][k]-r[b0][k] for r in rows])
            rr[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                       lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(s,indent=2))
    print(s,flush=True)


if __name__=="__main__":
    main()