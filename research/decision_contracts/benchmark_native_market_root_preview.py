"""Probe market-aware root commitments before the same learned scheduling chain."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_nuclear_storage_credit as b
from . import benchmark_native_service as service
from .benchmark_native_anchor_credit_uprate import apply
from .benchmark_native_anchor_carbon_swap import root_trial
from .benchmark_native_cancel_clean_screen import cancel_clean
from .benchmark_native_cancel_clean_reverse_screen import reverse_clean
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_topology_cache import PathCache
from .benchmark_native_decoder import T,U,V,TC,TF,dispatch

@contextmanager
def anchor(mode):
    old=service.physics_anchor
    def revised(c):
        y,q=old(c)
        root=int(c.topology[-1,0])
        if mode=="control" or c.st[root,TC]<1.e-6 or -c.costs[2]<=c.st[root,TF]:
            return y,q
        # A controlled exploration seed, not authorization to increase carbon.
        # One root episode from the current availability envelope; full final
        # schedule is compared against the plain anchor and the carbon guard.
        x,_,g,k=root_trial(q[2],q[5],c.st,c.costs,root,1.e8,False)
        if k<=0:
            return y,q
        changed=(x[U,root]>.5)&(q[2][U,root]<.5)
        z=y.copy()
        z[root,changed,0]=1.5
        z[root,changed,1]=x[T,root,changed]/c.st[root,TC]-.70
        return z,dispatch(c,z)
    service.physics_anchor=revised
    try:
        yield
    finally:
        service.physics_anchor=old

def plan(net,recipes,rank,ck,r,mode):
    memo=PathCache()
    with anchor(mode):
        data,c,q=b.base_plan(net,recipes,rank,ck,r,memo)
    q=b.extend(c,q,14,memo)
    t,_,_=b.apply_tree(c,q,False)
    q,_,_=b.policy(c,q,memo(c,14),memo(c,4),"bridge",t)
    q=apply(c,q,"either")[0]
    paths=memo(c,8)
    x,f,g,_,_=cancel_clean(q[2],q[4],c.st,c.costs,*paths,True)
    x,f,h,_=reverse_clean(x,f,c.st,c.costs,*paths,True)
    return data,c,(q[0]-g-h,q[1],x,q[3],f,q[5])

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    for n in ("cohort","checkpoint","out"):
        arg.add_argument("--"+n,type=Path,required=True)
    opt=arg.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    import logging
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    arms=("control","market")
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            times={m:[] for m in arms}; result={}
            for j in range(3):
                for m in (arms if (i+j)%2==0 else arms[::-1]):
                    t=perf_counter();result[m]=plan(net,recipes,rank,ck,r,m);times[m].append(perf_counter()-t)
            data,c,q=result["control"]
            model=b.d.build_uc_model(data)
            z=result["market"][2]
            row=dict(r,protected=bool(guard(c,q,z,True)))
            for m,(data,c,x) in result.items():
                root=int(c.topology[-1,0])
                row[m]=dict(b.validate(data,c,x,model,median(times[m][1:])),
                            root_on=int(x[2][U,root].sum()), root_fossil=float(x[2][T,root].sum()))
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,round(row["market"]["eur"]-row["control"]["eur"]),row["protected"],flush=True)
    result=dict(n=len(rows),protected=sum(r["protected"] for r in rows),max_audit=max(r[m]["audit"] for r in rows for m in arms))
    for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports","root_on","root_fossil"):
        v=np.array([r["market"][k]-r["control"][k] for r in rows])
        result[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                       protected_total=float(sum(x for x,r in zip(v,rows) if r["protected"])),
                       lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)

if __name__=="__main__":
    main()
