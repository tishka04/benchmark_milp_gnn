"""Guarded cluster-versus-single end-to-end replay, with an identical carbon tail."""
from argparse import ArgumentParser
from contextlib import contextmanager
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_cluster_commitment_signal import offer
from .benchmark_native_anchor_credit_uprate import apply
from .benchmark_native_decoder import as_plan
from .benchmark_native_signal_portfolio import guard
from src.operational_exit.physics import PHYSICS,validate_dispatch


@contextmanager
def install(raw,adjusted):
    base=b.d.base
    data,c,q,y,tr=raw
    def inject(net,r):
        if adjusted is not None:
            v=b.d.dispatch(c,adjusted)
            return data,c,v,adjusted.copy(),tr
        return data,c,tuple(a.copy() if isinstance(a,np.ndarray) else a for a in q),y.copy(),tr
    b.d.base=inject
    try:
        yield
    finally:
        b.d.base=base


def finish(net,recipes,rank,ck,r,raw,adjusted,memo):
    with install(raw,adjusted):
        data,c,q=b.base_plan(net,recipes,rank,ck,r,memo)
        q=b.extend(c,q,14,memo)
        t,_,_=b.apply_tree(c,q,False)
        q,_,_=b.policy(c,q,memo(c,14),memo(c,4),"bridge",t)
    return apply(c,q,"either")[0]


def verify(data,q):
    check=validate_dispatch(data,dict(physics=PHYSICS,zones=data.zones,periods=data.periods,
        lines=list(data.lines),values={k:v.tolist() for k,v in as_plan(q).items()}))
    assert check["valid"] and np.isclose(check["cost"],q[0],rtol=1.e-10,atol=1.e-4),check
    return check


def run(net,recipes,rank,ck,r,mode):
    raw=b.d.base(net,r)
    data,c,q,y,_=raw
    memo=b.PathCache()
    fallback=finish(net,recipes,rank,ck,r,raw,None,memo)
    count=0
    cand=None
    keep=False
    if mode!="control":
        group,_=offer(c,q,mode)
        count=len(group)
        if count:
            adjusted=y.copy()
            for z,a,e in group:
                adjusted[z,a:e,0]=-1.5
            cand=finish(net,recipes,rank,ck,r,raw,adjusted,memo)
            keep=cand[0]<fallback[0]-1.e-7 and guard(c,fallback,cand,True)
    result=cand if keep else fallback
    check=verify(data,result)
    return c,result,check,keep,count


def main():
    parser=ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    arms=("control","single","cluster")
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            times={m:[] for m in arms};out={}
            for rep in range(3):
                for m in (arms if (i+rep)%2==0 else arms[::-1]):
                    t=perf_counter();out[m]=run(net,recipes,rank,ck,r,m);times[m].append(perf_counter()-t)
            row=dict(r)
            for m,(c,w,q,keep,count) in out.items():
                row[m]=dict(b.d.metrics(c,w,median(times[m][1:])),kept=bool(keep),units=int(count),
                            audit=q["max_physical_residual"])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(m,row[m]["kept"],round(row[m]["eur"]-row["control"]["eur"])) for m in arms[1:]],flush=True)
    s=dict(n=len(rows),max_audit=max(r[m]["audit"] for r in rows for m in arms),
           kept={m:sum(r[m]["kept"] for r in rows) for m in arms})
    for m,b0 in (("single","control"),("cluster","control"),("cluster","single")):
        rr=s[m+"__"+b0]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            v=np.array([r[m][k]-r[b0][k] for r in rows])
            rr[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                       lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(s,indent=2))
    print(s,flush=True)


if __name__=="__main__":
    main()