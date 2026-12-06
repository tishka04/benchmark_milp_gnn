"""Recover additional feasible thermal reductions after a first tree pass."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_anchor_carbon_swap import root_trial
from .benchmark_native_anchor_tree_credit import route_credit
from .benchmark_native_joint_ramp_credit import joint
from .benchmark_native_signal_portfolio import guard


def combo(c,q,mode):
    x,f,g,credit=route_credit(q[2],q[4],c.topology,c.st,c.costs)
    root=int(c.topology[-1,0])
    extra=0.
    extra_count=0
    for _ in range(mode):
        base=(q[0]-g,q[1],x,q[3],f,q[5])
        x1,f1,g1,c1,_=joint(c,base,False)
        if c1<1.e-6:
            break
        x,f=x1,f1
        g+=g1;credit+=c1;extra+=c1;extra_count+=1
    base=(q[0]-g,q[1],x,q[3],f,q[5])
    x,m,j,k=root_trial(x,q[5],c.st,c.costs,root,.9*credit,False)
    final=(q[0]-g-j,q[1],x,q[3],f,m)
    assert guard(c,q,base,True) and guard(c,q,final,True)
    return base,final,credit,k,extra,extra_count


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
    arms=("chronological","one_extra","two_extra")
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
            times={m:[] for m in arms};plans={}
            for rep in range(5):
                for m in (arms if (i+rep)%2==0 else arms[::-1]):
                    t0=perf_counter();plans[m]=combo(c,q,arms.index(m));times[m].append(perf_counter()-t0)
            for label,(n,w,credit,k,extra,count) in plans.items():
                row[label]=dict(b.validate(data,c,w,model,median(times[label][1:])),
                                credit_only=b.validate(data,c,n,model,0.),
                                credit=float(credit),on_hours=int(k),new_credit=float(extra),pass_count=int(count))
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(m,round(row[m]["new_credit"]),round(row[m]["eur"]-row["chronological"]["eur"])) for m in arms],flush=True)
    summ=dict(n=len(rows),max_audit=max(r[m]["audit"] for r in rows for m in ("control",*arms)))
    for m,b0 in (("one_extra","chronological"),("two_extra","one_extra"),("two_extra","chronological")):
        rr=summ[m+"__"+b0]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports","credit"):
            v=np.array([r[m][k]-r[b0][k] for r in rows])
            rr[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                       lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)


if __name__=="__main__":
    main()