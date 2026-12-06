"""Cancel costly storage cycling using nuclear headroom and release already-generated exports."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_continue_shutdown import validate
from .benchmark_native_decoder import T,U,SL,Q,PQ,DB,N,NK,O,WW,SW,WI,SO,C,B,BM,P,PD,PM,BP,BE,BC,BR,PP,PE,PC,PR
from .benchmark_native_nuclear_thermal_tree import apply_tree
from .benchmark_native_prior_hour_bridge_safe import policy
from .benchmark_native_reinvest_service import base_plan,extend
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_route_service_tree import clipmin
from .benchmark_native_export_nuclear import nuclear_headroom
from .benchmark_native_topology_cache import PathCache


@njit(cache=True)
def cycle_credit(q0,f0,m0,st,par,rr,ix,root,programmed,nuclear):
    q,f,m=q0.copy(),f0.copy(),m0.copy()
    dt,price,spill,over,market_cap=par[0],par[2],par[4],par[6],par[12]
    eps=.05
    H=q.shape[2]
    sold=0.
    gain=0.
    moves=0
    for early in range(H-1):
        if m[0,early]>1.e-9 or market_cap-m[1,early]<eps:
            continue
        for ri in ix[root]:
            if ri<0 or market_cap-m[1,early]<eps:
                break
            dest=rr[ri];z=int(dest[0,0])
            room=room_path(f,dest,early)
            if room<eps:
                continue
            for kind in range(2):
                if kind==0:
                    ch,dis,soc,mode,pi,ei,ci,rt=C,B,Q,BM,BP,BE,BC,BR
                    ec,ed=par[7],par[8]
                else:
                    ch,dis,soc,mode,pi,ei,ci,rt=P,PD,PQ,PM,PP,PE,PC,PR
                    ec,ed=par[9],par[10]
                if st[z,pi]<eps or st[z,ei]<eps or q[ch,z,early]<eps:
                    continue
                power,cycle,ret=st[z,pi],st[z,ci],st[z,rt]
                if min(ec,ed,ret)<=0.:
                    continue
                for late in range(early+1,H):
                    head=min(q[ch,z,early],room,market_cap-m[1,early])
                    if head<eps:
                        break
                    if q[dis,z,late]<eps:
                        continue
                    ratio=ec*ed*ret**(late-early)
                    if ratio<1.e-12:
                        continue
                    cap=min(head,q[dis,z,late]/ratio)
                    for h in range(early,late):
                        cap=min(cap,max(0.,q[soc,z,h])/(dt*ec*ret**(h-early)))
                    if cap<eps:
                        continue
                    for ri1 in ix[z]:
                        if ri1<0 or cap<eps:
                            break
                        source=rr[ri1];j=int(source[0,0])
                        available=room_path(f,source,late)
                        for si in (O,WW,SW,N):
                            if si==N and not nuclear:
                                continue
                            x=clipmin(cap,max(0.,min((nuclear_headroom(q,st,j,late) if si==N else q[si,j,late]),available))/ratio,programmed)
                            saved=-price+ratio*(-st[j,NK] if si==N else (over if si==O else spill))+cycle*(1.+ratio)
                            if x<eps or saved<=0.:
                                continue
                            replaced=x*ratio
                            q[si,j,late]+=replaced if si==N else -replaced
                            if si==WW:
                                q[WI,j,late]+=replaced
                            if si==SW:
                                q[SO,j,late]+=replaced
                            q[dis,z,late]-=replaced
                            q[ch,z,early]-=x
                            for h in range(early,late):
                                q[soc,z,h]-=dt*ec*x*ret**(h-early)
                            m[1,early]+=x
                            m[2,early]=0.
                            send_path(f,source,late,replaced)
                            send_path(f,dest,early,x)
                            cap-=x
                            room-=x
                            available-=replaced
                            gain+=dt*x*saved
                            sold+=dt*x
                            moves+=1
                            if cap<eps:
                                break
    return q,f,m,gain,sold,moves


def step(c,q,paths,allow_nuclear):
    rr,ix=paths
    root=int(c.topology[-1,0])
    x,f,m,g,vol,n=cycle_credit(q[2],q[4],q[5],c.st,c.costs,rr,ix,root,False,allow_nuclear)
    return (q[0]-g,q[1],x,q[3],f,m),n


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        memo=PathCache()
        data,c,q=base_plan(net,recipes,rank,ck,r,memo)
        q=extend(c,q,14,memo)
        t,_,_=apply_tree(c,q,False)
        q,_,_=policy(c,q,memo(c,14),memo(c,4),"bridge",t)
        paths=memo(c,14)
        arms=("without_nuclear","with_nuclear")
        m=d.build_uc_model(data)
        row=dict(r,control=validate(data,c,q,m,0.))
        times={a:[] for a in arms}; out={}
        for rep in range(5):
            for arm in (arms if (i+rep)%2==0 else arms[::-1]):
                t0=perf_counter();out[arm]=step(c,q,paths,arm=="with_nuclear");times[arm].append(perf_counter()-t0)
        for arm,(w,n) in out.items():
            assert np.array_equal(w[2][[T,U,SL,DB]],q[2][[T,U,SL,DB]])
            assert np.allclose(w[2][[Q,PQ],:,-1],q[2][[Q,PQ],:,-1],atol=1e-8,rtol=0.)
            assert np.array_equal(w[5][0],q[5][0])
            assert np.all(w[5][1]>=q[5][1]-1e-8)
            row[arm]=dict(validate(data,c,w,m,float(np.median(times[arm][1:]))),moves=int(n))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(a,row[a]["moves"],round(row[a]["eur"]-row["control"]["eur"])) for a in out],flush=True)
    summ=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("control","without_nuclear","with_nuclear")))
    for a,b in (("without_nuclear","control"),("with_nuclear","control"),("with_nuclear","without_nuclear")):
        m=summ[a+"__"+b]={}
        for k in ("eur","eur_excl_ens","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            v=np.array([r[a][k]-r[b][k] for r in rows])
            m[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1e-6).sum()),higher=int((v>1e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)


if __name__=="__main__":
    main()
