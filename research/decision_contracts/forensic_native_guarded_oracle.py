"""Offline-only bounded MILP diagnostics at no-worse direct CO2 and zonal ENS."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
from statistics import median

import numpy as np
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_anchor_credit_uprate import apply
from .benchmark_native_decoder import T,SL,as_plan
from .benchmark_low_transfer import evaluate
from .benchmark_native_highs_forensics import trace


def finite(x):
    return float(x) if x is not None and np.isfinite(x) else None


def main():
    from pyomo.contrib.appsi.solvers import Highs
    from pyomo.environ import Constraint
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    parser.add_argument("--limit",type=float,default=30.)
    parser.add_argument("--count",type=int,default=4)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    source=json.loads(opt.cohort.read_bytes())["test"]
    source=sorted(source,key=lambda r:hashlib.sha256(("guarded-oracle-v1|"+r["scenario_id"]).encode()).hexdigest())[:opt.count]
    rows=[]
    for i,r in enumerate(source):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            memo=b.PathCache()
            data,c,q=b.base_plan(net,recipes,rank,ck,r,memo)
            q=b.extend(c,q,14,memo)
            t,_,_=b.apply_tree(c,q,False)
            q,_,_=b.policy(c,q,memo(c,14),memo(c,4),"bridge",t)
            q=apply(c,q,"either")[0]
            m=b.d.build_uc_model(data)
            audit=evaluate(data,as_plan(q),model=m)
            assert not audit["infeasibilities"] and np.isclose(audit["objective"],q[0],rtol=1.e-10,atol=1.e-4)
            row=dict(r,reference_only=True,limit=opt.limit,baseline=trace(m))
            for zi,z in enumerate(data.zones):
                for hi,h in enumerate(data.periods):
                    m.unserved[z,h].setub(float(q[2][SL,zi,hi])+1.e-7)
            m.offline_emission_cap=Constraint(expr=sum(m.p_thermal.values())<=float(q[2][T].sum())+1.e-6)
            m.offline_import_cap=Constraint(expr=sum(m.net_import.values())<=float(q[5][0].sum())+1.e-6)
            h=Highs()
            h.config.warmstart=True
            h.config.load_solution=False
            h.config.time_limit=opt.limit
            h.highs_options.update(dict(threads=1,random_seed=102,mip_rel_gap=.0001))
            s=h.solve(m)
            row.update(status=str(s.termination_condition),upper=finite(s.best_feasible_objective),
                       lower=finite(s.best_objective_bound),wall=finite(s.wallclock_time))
            if row["upper"] is not None:
                s.solution_loader.load_vars()
                v=trace(m)
                assert v["eur"]<=q[0]+1.e-3
                assert sum(v["hourly"]["p_thermal"])<=q[2][T].sum()+1.e-3
                assert sum(v["hourly"]["unserved"])<=q[2][SL].sum()+1.e-3
                assert sum(v["hourly"]["net_import"])<=q[5][0].sum()+1.e-3
                for zi,z in enumerate(data.zones):
                    for hi,h0 in enumerate(data.periods):
                        assert m.unserved[z,h0].value<=q[2][SL,zi,hi]+1.e-5
                row["guarded"]=v
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1, row["status"],row["baseline"]["eur"],row["upper"],row["lower"],flush=True)
    rr=[r for r in rows if "guarded" in r]
    summ=dict(n=len(rows),with_incumbent=len(rr),optimal=sum(r["status"].endswith(".optimal") for r in rr),
              pos=sum(r["baseline"]["eur"]-r["guarded"]["eur"]>1e-4 for r in rr))
    for k in ("eur",*rr[0]["baseline"]["components"]) if rr else ():
        z=[(r["baseline"]["eur"]-r["guarded"]["eur"]) if k=="eur" else
           (r["baseline"]["components"][k]-r["guarded"]["components"][k]) for r in rr]
        summ[k]=dict(med=float(median(z)),total=float(sum(z)))
    (opt.out/"summary.json").write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)


if __name__=="__main__":
    main()