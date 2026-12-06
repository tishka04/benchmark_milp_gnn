"""Count where fixed-terminal hydro fails to reach unserved load on a tree."""
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_anchor_credit_uprate import apply
from .benchmark_native_decoder import H,HQ,HE,HC,SL,O,WW,SW
from .benchmark_native_export_nuclear import nuclear_headroom


@njit(cache=True)
def reach(topology,f,supply):
    x=supply.copy()
    up=np.zeros_like(x);down=np.zeros_like(x)
    for k in range(len(topology)-1):
        a,b,l,sg,cap=topology[k];a,b,l=int(a),int(b),int(l)
        up[a]=np.minimum(x[a],np.maximum(0.,cap-sg*f[l]))
        x[b]+=up[a]
    for k in range(len(topology)-2,-1,-1):
        a,b,l,sg,cap=topology[k];a,b,l=int(a),int(b),int(l)
        down[a]=np.minimum(np.maximum(0.,x[b]+down[b]-up[a]),np.maximum(0.,cap+sg*f[l]))
    return x+down


@njit(cache=True)
def screen(x,f,st,par,topology):
    dt=par[0]; n,nt=x[SL].shape
    physical=np.zeros((n,nt))
    replacement=np.zeros((n,nt))
    available=x[O]+x[WW]+x[SW]
    for z in range(n):
        for h in range(nt):
            available[z,h]+=nuclear_headroom(x,st,z,h)
    reachable=reach(topology,f,available)
    for z in range(n):
        if st[z,HE]<.03:continue
        for t in range(nt-1):
            now=max(0.,st[z,HC]-x[H,z,t])
            if now<.03:continue
            for late in range(t+1,nt):
                now=min(now,max(0.,x[HQ,z,late-1])/dt)
                if now<.03:break
                a=min(now,x[H,z,late])
                physical[z,t]=max(physical[z,t],a)
                replacement[z,t]=max(replacement[z,t],min(a,reachable[z,late]))
    r0=reach(topology,f,physical)
    r1=reach(topology,f,replacement)
    dims=np.zeros(4,dtype=np.int64)
    for h in range(nt-1):
        for z in range(n):
            if x[SL,z,h]<.03:continue
            dims[0]+=1
            if np.max(physical[:,h])>=.03:dims[1]+=1
            if r0[z,h]>=.03:dims[2]+=1
            if r1[z,h]>=.03:dims[3]+=1
    return dims


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            memo=b.PathCache()
            d,c,q=b.base_plan(net,recipes,rank,ck,r,memo)
            q=b.extend(c,q,14,memo)
            t,_,_=b.apply_tree(c,q,False)
            q,_,_=b.policy(c,q,memo(c,14),memo(c,4),"bridge",t)
            q=apply(c,q,"either")[0]
            vals=screen(q[2],q[4],c.st,c.costs,c.topology)
            row=dict(r,counts=vals.tolist(),base_ens=q[1])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,row["counts"],flush=True)
    a=np.asarray([r["counts"] for r in rows])
    summ=dict(n=len(rows),baseline_ens=sum(r["base_ens"] for r in rows),
              categories=["unserved_node_hours","possible_advance_anywhere","can_reach_shortage","can_also_replace_late_output"],
              totals=a.sum(0).tolist(),cases_positive=(a>0).sum(0).tolist())
    (opt.out/"summary.json").write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)


if __name__=="__main__":
    main()