"""All-depth tree exchange with identical arithmetic and fixed ReLU branches."""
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
def tree_substitution(q0,f0,topo,st,par,programmed):
    q,f=q0.copy(),f0.copy()
    n,nt=q[T].shape
    down=np.empty(n);up=np.empty(n);exchange=np.empty(n)
    request=np.empty(n);sell=np.empty(n);buy=np.empty(n)
    gain=0.;moves=0.
    dt=par[0]
    for h in range(nt):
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
def apply_tree(c,q,programmed):
    sources=c.st[c.st[:,NC]>0.,NK]
    targets=c.st[c.st[:,TC]>0.,TF]
    if not len(sources) or not len(targets) or np.max(sources)>=np.min(targets):
        return q,0.,0
    x,f,g,v=tree_substitution(q[2],q[4],c.topology,c.st,c.costs,programmed)
    assert g>=-1e-6
    return (q[0]-g,q[1],x,q[3],f,q[5]),v,0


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
    arms=("path14","tree","fixed_relu")
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        memo=PathCache()
        data,c,q=base_plan(net,recipes,rank,ck,r,memo)
        q=extend(c,q,14,memo);paths=memo(c,14)
        model=d.build_uc_model(data)
        row=dict(r,control=validate(data,c,q,model,0.0))
        times={a:[] for a in arms};plans={}
        for rep in range(7):
            shift=(i+rep)%3
            seq=arms[shift:]+arms[:shift]
            if (i+rep)//3%2:seq=seq[::-1]
            for a in seq:
                t=perf_counter()
                plans[a]=path_swap(c,q,paths) if a=="path14" else apply_tree(c,q,a=="fixed_relu")
                times[a].append(perf_counter()-t)
        for a,(p,v,n) in plans.items():
            assert p[0]<=q[0]+1e-6
            assert np.allclose(p[2][[T,N]].sum(axis=(0,1)),q[2][[T,N]].sum(axis=(0,1)),atol=1e-7,rtol=0.)
            mask=~np.isin(np.arange(len(p[2])),(T,N))
            assert np.array_equal(p[2][mask],q[2][mask])
            assert np.all(p[2][T]<=q[2][T]+1e-8) and np.all(p[2][N]>=q[2][N]-1e-8)
            row[a]=dict(validate(data,c,p,model,float(np.median(times[a][1:]))),shift_mwh=v)
        a,b=plans["tree"][0],plans["fixed_relu"][0]
        assert abs(a[0]-b[0])<1e-6
        assert all(np.allclose(a[j],b[j],rtol=0.,atol=1e-8) for j in (2,3,4,5))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(a,round(row[a]["eur"]-row["control"]["eur"])) for a in arms],flush=True)
    report=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("control",)+arms))
    for a,b in (("path14","control"),("tree","control"),("tree","path14"),("fixed_relu","tree")):
        m=report[a+"__"+b]={}
        for k in ("eur","eur_excl_ens","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            v=np.array([r[a][k]-r[b][k] for r in rows])
            m[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
