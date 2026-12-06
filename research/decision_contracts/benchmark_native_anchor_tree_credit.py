"""Spend only newly recovered interzone fossil credits on market-anchor output."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_anchor_carbon_swap as a
from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_coordinate import tb
from .benchmark_native_decoder import T,O,WW,SW,WI,SO,TC,TF
from .benchmark_native_signal_portfolio import guard


@njit(cache=True)
def route_credit(x0,f0,topo,st,par):
    x,f=x0.copy(),f0.copy()
    n,nt=x[T].shape
    root=int(topo[-1,0])
    dt=par[0]
    gain,credit=0.,0.
    local_supply=np.zeros(n);local_sink=np.zeros(n)
    supply=np.zeros(n);sink=np.zeros(n)
    export=np.zeros(n);take=np.zeros(n)
    to_sell=np.zeros(n);to_buy=np.zeros(n)
    for h in range(nt):
        for k in range(n):
            local_supply[k]=max(0.,x[O,k,h])+max(0.,x[WW,k,h])+max(0.,x[SW,k,h])
            lo,_=tb(x,st,k,h)
            local_sink[k]=max(0.,x[T,k,h]-lo) if k!=root and st[k,TC]>0. else 0.
        supply[:]=local_supply
        sink[:]=local_sink
        for i in range(n-1):
            k,p,l,sg,cap=topo[i];k,p,l=int(k),int(p),int(l)
            flow=sg*f[l,h]
            export[k]=min(max(0.,cap-flow),max(-max(0.,cap+flow),supply[k]-sink[k]))
            supply[p]+=max(0.,export[k])
            sink[p]+=max(0.,-export[k])
        for i in range(n-1,-1,-1):
            k,p,l,sg,_=topo[i];k,p,l=int(k),int(p),int(l)
            if p<0:
                take[k]=0.
            else:
                up=min(to_sell[p],max(0.,export[k]))
                dn=min(to_buy[p],max(0.,-export[k]))
                to_sell[p]-=up;to_buy[p]-=dn
                take[k]=up-dn
                f[l,h]+=sg*take[k]
            unused=min(supply[k],max(0.,sink[k]+take[k]))
            replace=max(0.,unused-take[k])
            src=min(unused,local_supply[k]);dest=min(replace,local_sink[k])
            x[T,k,h]-=dest
            for si,pi in ((O,-1),(WW,WI),(SW,SO)):
                used=min(src,x[si,k,h]);src-=used
                x[si,k,h]-=used
                if pi>=0:x[pi,k,h]+=used
                gain+=dt*used*(par[6] if si==O else par[4])
            gain+=dt*dest*st[k,TF]
            credit+=dest
            to_sell[k]=max(0.,unused-min(unused,local_supply[k]))
            to_buy[k]=max(0.,replace-dest)
    return x,f,gain,credit


def apply(c,q,mode):
    root=int(c.topology[-1,0])
    x,f,g,credit=route_credit(q[2],q[4],c.topology,c.st,c.costs)
    m=q[5]
    length=0
    if mode>0:
        x,m,j,length=a.root_trial(x,m,c.st,c.costs,root,.9*credit,mode==2)
        g+=j
    w=(q[0]-g,q[1],x,q[3],f,m)
    assert guard(c,q,w,True)
    return w,credit*c.costs[0],length


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("cohort","checkpoint","out"):
        parser.add_argument("--"+name,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    modes=("local_credit","local_swap","tree_credit","tree_swap","fixed_relu")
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
            times={m:[] for m in modes};plans={}
            for rep in range(5):
                for m in (modes if (i+rep)%2==0 else modes[::-1]):
                    j=modes.index(m)
                    t0=perf_counter();plans[m]=(a.apply(c,q,j) if j<2 else apply(c,q,j-2))
                    times[m].append(perf_counter()-t0)
            for x,y in zip(plans["fixed_relu"][0][2:],plans["tree_swap"][0][2:]):
                assert np.allclose(x,y,atol=1.e-8,rtol=0.)
            for label,(w,credit,length) in plans.items():
                row[label]=dict(b.validate(data,c,w,model,median(times[label][1:])),
                                credit_mwh=float(credit),added_on_hours=int(length))
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(m,round(row[m]["credit_mwh"]),row[m]["added_on_hours"],
                        round(row[m]["eur"]-row["control"]["eur"])) for m in modes],flush=True)
    summ=dict(n=len(rows),credit_cases={m:sum(r[m]["credit_mwh"]>1e-6 for r in rows) for m in modes},
              swap_cases={m:sum(r[m]["added_on_hours"]>0 for r in rows) for m in modes},
              max_audit=max(r[m]["audit"] for r in rows for m in ("control",*modes)))
    for m,b0 in (("tree_credit","local_credit"),("tree_swap","tree_credit"),("tree_swap","local_swap"),("tree_swap","control"),("fixed_relu","tree_swap")):
        rr=summ[m+"__"+b0]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            v=np.array([r[m][k]-r[b0][k] for r in rows])
            rr[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                       lower=int((v< -1e-6).sum()),higher=int((v>1e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)


if __name__=="__main__":
    main()