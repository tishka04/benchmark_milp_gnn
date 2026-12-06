"""Development-only clean-charge order ablation: identical moves, three sweep alternatives."""
import argparse
import inspect
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_clean_charge_shift as cs
from . import benchmark_native_clean_charge_distill as cd


def ordered_move():
    # Compile one loop with invariant order flags. Keep every limit and reward unchanged.
    source = inspect.getsource(cs.move_charge.py_func)
    source = source[source.index("def move_charge"):]
    source = source.replace("def move_charge(q0, f0, st, par, routes, near):",
                            "def sweep(q0, f0, st, par, routes, near, reverse_old, reverse_new):")
    source = source.replace("            for old in range(horizon):",
                            "            for oi in range(horizon):\n                old = horizon-1-oi if reverse_old else oi")
    source = source.replace("                for new in range(horizon):",
                            "                for ni in range(horizon):\n                    new = horizon-1-ni if reverse_new else ni")
    assert source.count("if reverse_")==2
    env = dict(vars(cs))
    exec(compile(source,"<charge_order_from_frozen_rule>","exec"),env)
    return njit(env["sweep"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cohort","checkpoint","out"):
        p.add_argument("--"+key, type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=cd.b.d.get_models()
    ck=torch.load(a.checkpoint,weights_only=True)
    rank=cd.b.d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    sweep = ordered_move()
    variants = {"forward": None, "reverse_old":(True,False), "reverse_new":(False,True),
                "reverse_both":(True,True)}
    names = tuple(variants)
    rows = []
    for i,r in enumerate(json.loads(a.cohort.read_bytes())["test"]):
        dst=a.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,q=cd.plan(net,recipes,rank,ck,r,"control")
            audit=cd.b.d.build_uc_model(data)
            rr,ix=cd.PathCache()(c,8)
            inp=(q[2],q[4],c.st,c.costs,rr,ix)
            reference=cs.move_charge(*inp)
            assert all(np.array_equal(x,y) for x,y in zip(reference,sweep(*inp,False,False)))
            row=dict(r)
            def run(k):
                args=variants[k]
                return cs.move_charge(*inp) if args is None else sweep(*inp,*args)
            samples={k:[] for k in names}
            for k in names:
                value=run(k)
                assert np.all(value[0][cs.T] <= q[2][cs.T] + 1.e-9)
                row[k]=cd.validate(q,value,data,c,audit,0.)
            for j in range(8):
                for k in names[j%4:]+names[:j%4]:
                    t=perf_counter()
                    run(k)
                    samples[k].append(perf_counter()-t)
            for k in names:
                row[k]["seconds"]=median(samples[k])
            # Retrospective ceiling, not a latency or learning claim.
            f=row["forward"]
            allowed=[k for k in names if row[k]["direct_co2_t"]<=f["direct_co2_t"]+1.e-6]
            best=min(allowed,key=lambda k:row[k]["eur"])
            row["hindsight_no_more_carbon"]=dict(row[best],choice=best)
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1,[round(row[k]["eur"]-row["forward"]["eur"]) for k in names],flush=True)
    out={}
    for k in names[1:]+("hindsight_no_more_carbon",):
        out[k]={}
        for metric in ("eur","ens","direct_co2_t","seconds"):
            if k.startswith("hindsight") and metric=="seconds":
                continue
            d=np.array([r[k][metric]-r["forward"][metric] for r in rows])
            out[k][metric]=dict(median=float(np.median(d)),p90=float(np.quantile(d,.9)),total=float(d.sum()),
                                lower=int(sum(d< -1.e-6)),higher=int(sum(d>1.e-6)))
    (a.out/"summary.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2),flush=True)


if __name__=="__main__":
    main()
