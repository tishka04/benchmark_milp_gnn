"""Independent tree-cut certificates for each single-hour nuclear/fossil edit."""
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_decoder import T,N
from .benchmark_native_export_nuclear import nuclear_headroom
from .benchmark_native_nuclear_thermal_tree import apply_tree
from .benchmark_native_reinvest_service import base_plan,extend
from .benchmark_native_storage_thermal import thermal_room
from .benchmark_native_topology_cache import PathCache
from .collect_native_nuclear_order import tree_ordered


@njit(cache=True)
def cut(supply,demand,topo,f):
    sink_side=supply.copy()
    source_side=demand.copy()
    for j,p,l,sg,cap in topo:
        j,p,l=int(j),int(p),int(l)
        if p<0:
            return min(sink_side[j],source_side[j])
        signed=sg*f[l]
        # Child->parent arc contributes if the child is on source side.
        sink_side[p]+=min(sink_side[j],source_side[j]+max(0.,cap-signed))
        source_side[p]+=min(source_side[j],sink_side[j]+max(0.,cap+signed))
    return np.nan


@njit(cache=True)
def margins(x,st,h):
    n=x.shape[1]
    a=np.empty(n);b=np.empty(n)
    for k in range(n):
        a[k]=nuclear_headroom(x,st,k,h)
        b[k]=thermal_room(x,st,k,h)
    return a,b


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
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
        memo=PathCache()
        _,c,q=base_plan(net,recipes,rank,ck,r,memo)
        q=extend(c,q,14,memo)
        expected,_,_=apply_tree(c,q,False)
        x,f=q[2],q[4]
        moved=0.
        worst=0.
        n_pos=0
        for h in range(x.shape[2]):
            a,b=margins(x,c.st,h)
            cap=cut(a,b,c.topology,f[:,h])
            x,f,_,v=tree_ordered(x,f,c.topology,c.st,c.costs,False,np.array([h],dtype=np.int64))
            moved+=v
            worst=max(worst,abs(cap*c.costs[0]-v))
            n_pos+=int(v>1e-8)
            assert abs(cap*c.costs[0]-v)<1e-7,(r,h,cap,v)
        assert np.allclose(x,expected[2],atol=1e-8,rtol=0.)
        assert np.allclose(f,expected[4],atol=1e-8,rtol=0.)
        rec=dict(r,hours=x.shape[2],positive_hours=n_pos,mwh=moved,max_hour_error=float(worst))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,n_pos,round(moved,2),worst,flush=True)
    result=dict(n=len(rows),hours=sum(r["hours"] for r in rows),
                positive_hours=sum(r["positive_hours"] for r in rows),
                max_hour_error=max(r["max_hour_error"] for r in rows))
    (opt.out/"summary.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=="__main__":
    main()
