"""Audit temporal order alternatives and produce solver-free examples."""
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
from .benchmark_native_decoder import T,N,TC,TF,NC,NK
from .benchmark_native_export_nuclear import nuclear_headroom
from .benchmark_native_nuclear_thermal_swap import apply as path_swap
from .benchmark_native_reinvest_service import base_plan,extend
from .benchmark_native_storage_thermal import thermal_room
from .benchmark_native_topology_cache import PathCache


@njit(cache=True,inline="always")
def clipmin(a,b,programmed):
    return max(0.,a-max(0.,a-b)) if programmed else min(a,b)

@njit(cache=True)
def tree_ordered(q0,f0,topo,st,par,programmed,hours):
    q,f=q0.copy(),f0.copy()
    n,nt=q[T].shape
    down=np.empty(n);up=np.empty(n);exchange=np.empty(n)
    request=np.empty(n);sell=np.empty(n);buy=np.empty(n)
    gain=0.;moves=0.
    dt=par[0]
    for h in hours:
        down[:]=0.
        local=np.zeros(n)
        for k in range(n):
            local[k]=nuclear_headroom(q,st,k,h)
            down[k]=thermal_room(q,st,k,h)
        up[:]=local
        local_down=down.copy()
        for r in range(n-1):
            k,p,l,sg,cap=topo[r];k,p,l=int(k),int(p),int(l)
            flow=sg*f[l,h]
            lo=-max(0.,cap+flow);hi=max(0.,cap-flow)
            e=up[k]-down[k]
            if programmed:
                e=lo+max(0.,e-lo)-max(0.,e-hi)
            else:
                e=min(hi,max(lo,e))
            exchange[k]=e
            up[p]+=max(0.,e);down[p]+=max(0.,-e)
        for r in range(n-1,-1,-1):
            k,p,l,sg,cap=topo[r];k,p,l=int(k),int(p),int(l)
            if p<0:
                request[k]=0.
            else:
                e=exchange[k]
                a=clipmin(sell[p],max(0.,e),programmed)
                b=clipmin(buy[p],max(0.,-e),programmed)
                sell[p]=max(0.,sell[p]-a);buy[p]=max(0.,buy[p]-b)
                request[k]=a-b
                f[l,h]+=sg*request[k]
            a=clipmin(up[k],max(0.,down[k]+request[k]),programmed)
            b=max(0.,a-request[k])
            use=clipmin(a,local[k],programmed)
            serve=clipmin(b,local_down[k],programmed)
            q[N,k,h]+=use
            q[T,k,h]-=serve
            sell[k]=max(0.,a-use)
            buy[k]=max(0.,b-serve)
            gain+=dt*(st[k,TF]*serve-st[k,NK]*use)
            moves+=dt*serve
    return q,f,gain,moves


@njit(cache=True)
def margins(q,st):
    n,nt=q[T].shape
    occ=np.zeros((3,nt))
    for h in range(nt):
        for k in range(n):
            u=nuclear_headroom(q,st,k,h)
            w=thermal_room(q,st,k,h)
            occ[0,h]+=u
            occ[1,h]+=w
            occ[2,h]+=min(u,w)
    return occ


def profile(c,q):
    occ=margins(q[2],c.st)
    n,nt=q[2][T].shape
    v=np.minimum(occ[0],occ[1])
    den=max(1.,v.sum())
    features=[v[:nt//2].sum()/den,v[::2].sum()/den,np.abs(np.diff(v)).sum()/den,
              occ[2].sum()/den,np.count_nonzero(v>.05)/nt,v.max()/den]
    hours=np.arange(nt,dtype=np.int64)
    orders=dict(forward=hours,reverse=hours[::-1].copy(),
                odd_even=np.r_[hours[::2],hours[1::2]],margin=np.argsort(-v,kind="stable"))
    return [float(x) for x in features],orders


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
        model=d.build_uc_model(data)
        f,orders=profile(c,q)
        src=c.st[c.st[:,NC]>0.,NK];dsts=c.st[c.st[:,TC]>0.,TF]
        eligible=len(src)>0 and len(dsts)>0 and np.max(src)<np.min(dsts)
        row=dict(r,features=f,control=validate(data,c,q,model,0.))
        for name,order in orders.items():
            if eligible:
                u,fl,g,v=tree_ordered(q[2],q[4],c.topology,c.st,c.costs,False,order)
                y=(q[0]-g,q[1],u,q[3],fl,q[5])
            else:
                y=q
                v=0.
            mask=~np.isin(np.arange(len(y[2])),(T,N))
            assert np.array_equal(y[2][mask],q[2][mask])
            assert np.all(y[2][T]<=q[2][T]+1e-8) and np.all(y[2][N]>=q[2][N]-1e-8)
            row[name]=dict(validate(data,c,y,model,0.),shift_mwh=v)
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(a,round(row[a]["eur"]-row["forward"]["eur"],2)) for a in orders],flush=True)
    (opt.out/"label_rows.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
