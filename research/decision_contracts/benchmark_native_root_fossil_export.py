"""Audited fossil-export cost witness at unchanged commitments, not a promoted policy."""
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
from .benchmark_native_decoder import T,U,TC,TF,TR,TS,TD,TP,TU


@njit(cache=True)
def envelope(q,m,st,par,root,programmed):
    base=q[T,root]; u=q[U,root]
    a=st[root]; nt=len(base); z=base.copy()
    if -par[2]<=a[TF]:
        return z
    cap=np.where(u>.5,a[TC],0.0)
    for h in range(nt):
        cap[h]=min(cap[h],base[h]+(max(0.,par[12]-m[1,h]) if m[0,h]<1e-8 else 0.))
        if u[h]<.5:
            continue
        prev=u[h-1] if h else a[TU]
        if prev<.5:
            cap[h]=min(cap[h],a[TS])
        elif h==0:
            cap[h]=min(cap[h],a[TP]+a[TR])
        if h+1<nt and u[h+1]<.5:
            cap[h]=min(cap[h],a[TD])
    for h in range(1,nt):
        if u[h]>.5 and u[h-1]>.5:
            cap[h]=b.clipmin(cap[h],cap[h-1]+a[TR],programmed)
    for h in range(nt-2,-1,-1):
        if u[h]>.5 and u[h+1]>.5:
            cap[h]=b.clipmin(cap[h],cap[h+1]+a[TR],programmed)
    return np.maximum(base,cap)


def apply(c,q,programmed):
    root=int(c.topology[-1,0])
    pt=envelope(q[2],q[5],c.st,c.costs,root,programmed)
    add=pt-q[2][T,root]
    x=q[2].copy()
    market=q[5].copy()
    x[T,root]=pt
    market[1]+=add
    market[2,add>0.]=0.
    gain=(-c.costs[2]-c.st[root,TF])*c.costs[0]*float(add.sum())
    return q[0]-gain,q[1],x,q[3],q[4],market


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
            model=b.d.build_uc_model(data)
            row=dict(r,control=b.validate(data,c,q,model,0.))
            times={a:[] for a in (False,True)};plans={}
            for rep in range(7):
                for a in ((False,True) if (i+rep)%2==0 else (True,False)):
                    t0=perf_counter();plans[a]=apply(c,q,a);times[a].append(perf_counter()-t0)
            for x,y in zip(plans[False][2:],plans[True][2:]):
                assert np.allclose(x,y,atol=1.e-9,rtol=0.)
            for label,v in (("cost_witness",False),("fixed_relu",True)):
                row[label]=b.validate(data,c,plans[v],model,median(times[v][1:]))
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row["cost_witness"][k]-row["control"][k],3)) for k in ("eur","direct_co2_t","gross_exports")],flush=True)
    summ=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("control","cost_witness","fixed_relu")))
    for a,b0 in (("cost_witness","control"),("fixed_relu","cost_witness")):
        m=summ[a+"__"+b0]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            v=np.array([r[a][k]-r[b0][k] for r in rows])
            m[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1e-6).sum()),higher=int((v>1e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)


if __name__=="__main__":
    main()