"""Native opportunity screen: fossil-neutral prior-hour transfer enabling a shutdown."""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
from numba import njit
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_commit_route import room_path
from .benchmark_native_coordinate import tb
from .benchmark_native_decoder import T,U,V,TR,TS,TD,TM,TP,TU,TF,TK,NC,NK,WW,SW,O
from .benchmark_native_export_nuclear import nuclear_headroom
from .benchmark_native_reinvest_service import base_plan,extend
from .benchmark_native_topology_cache import PathCache


@njit(cache=True)
def clean_cover(x,f,st,topo):
    n,nt=x[T].shape
    local=np.maximum(0.,x[WW]+x[SW]+x[O])
    up=np.zeros_like(local)
    down=np.zeros_like(local)
    local_fuel=1e300
    for k in range(n):
        if st[k,TF]>0.:
            local_fuel=min(local_fuel,st[k,TF])
    for k in range(n):
        if st[k,NC]>0. and st[k,NK]<local_fuel:
            for h in range(nt):
                local[k,h]+=nuclear_headroom(x,st,k,h)
    for k in range(n-1):
        j,p,l,sg,cap=topo[k];j,p,l=int(j),int(p),int(l)
        for h in range(nt):
            up[j,h]=min(local[j,h],max(0.,cap-sg*f[l,h]))
            local[p,h]+=up[j,h]
    for k in range(n-1,-1,-1):
        j,p,l,sg,cap=topo[k];j,p,l=int(j),int(p),int(l)
        if p<0:
            continue
        for h in range(nt):
            down[j,h]=min(max(0.,local[p,h]+down[p,h]-up[j,h]),max(0.,cap+sg*f[l,h]))
    return local+down


@njit(cache=True)
def screen(x,f,st,topo,rr,ix):
    n,nt=x[T].shape
    cover=clean_cover(x,f,st,topo)
    blocked,early_ok,donor_ok,cover_ok=0,0,0,0
    vmax=0.
    best=np.empty(5)
    best[:]=-1.
    for k in range(n):
        end=0
        for a in range(1,nt):
            if x[U,k,a-1]<.5 or x[U,k,a]<.5:
                continue
            h=a-1
            stop=st[k,TD]*x[U,k,h]
            need=x[T,k,h]-stop
            if need<=1e-8:
                continue
            if end<=a:
                end=a+1
                while end<nt and x[U,k,end]>.5:
                    end+=1
            # At the pre-hour, preserve the previous transition and the minimum.
            prev=st[k,TP] if h==0 else x[T,k,h-1]
            on=st[k,TU] if h==0 else x[U,k,h-1]
            w=on-x[U,k,h]+x[V,k,h]
            lo=max(st[k,TM]*x[U,k,h],prev-st[k,TR]*x[U,k,h]-st[k,TD]*w)
            can_lower=stop>=lo-1e-8
            donor=-1
            if can_lower:
                for ri in ix[k]:
                    if ri<0:break
                    route=rr[ri];j=int(route[0,0])
                    if j==k or x[U,j,h]<.5 or abs(st[j,TF]-st[k,TF])>1e-8:
                        continue
                    _,hi=tb(x,st,j,h)
                    if min(hi-x[T,j,h],room_path(f,route,h))>=need-1e-8:
                        donor=j
                        break
            for b in range(a+1,end+1):
                if b-a not in (1,3,6) and b!=end:
                    continue
                if b<nt and x[T,k,b]>st[k,TS]*x[U,k,b]+1e-8:
                    continue
                blocked+=1
                if not can_lower:continue
                early_ok+=1
                if donor<0:continue
                donor_ok+=1
                p=x[T,k,a:b]
                if not np.all(cover[k,a:b]>=p-1e-8):continue
                if st[k,TF]*p.sum()<=st[k,TK]*(x[U,k,b]-x[V,k,b] if b<nt else 0.):
                    continue
                cover_ok+=1
                if p.sum()>vmax:
                    vmax=p.sum()
                    best[0]=k;best[1]=a;best[2]=b;best[3]=donor;best[4]=need
    return blocked,early_ok,donor_ok,cover_ok,vmax,best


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
        _,c,q=base_plan(net,recipes,rank,ck,r,memo)
        q=extend(c,q,14,memo)
        rr,ix=memo(c,14)
        a,b,d0,e,v,ex=screen(q[2],q[4],c.st,c.topology,rr,ix)
        row=dict(r,blocked=a,prior_hour_floor=b,donor_available=d0,clean_cover=e,top_candidate_mwh=v,best=ex.tolist())
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,a,b,d0,e,round(v,1),flush=True)
    report=dict(n=len(rows),cases_with_positive=sum(r["clean_cover"]>0 for r in rows),
                sums={k:sum(r[k] for r in rows) for k in ("blocked","prior_hour_floor","donor_available","clean_cover","top_candidate_mwh")})
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
