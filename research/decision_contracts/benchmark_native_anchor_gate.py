"""Use a cheap physical safety screen before changing the starting plan."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.milp.scenario_loader import load_scenario_data
from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_anticipation import tree
from .benchmark_native_service import run_rank
from .benchmark_native_train import physics_anchor
from .benchmark_native_signal_portfolio import final, posttail, perturb, guard
from .benchmark_native_signal_flex_budget import new_flex_intent
from .benchmark_native_decoder import SL,as_plan,dispatch,pack
from .benchmark_low_transfer import evaluate


def plan(data,net,recipes,rank,ck,arm):
    c=pack(data)
    selected="control"
    if arm!="control":
        y,q=physics_anchor(c)
        tr0=tree(c.topology)
        ref=d.correct(c,q,tr0)
        programmed=arm.endswith("relu")
        variants=[("fossil",perturb(c,q,y,"fossil_margin",programmed)),
                  ("flex",new_flex_intent(c,q,y,programmed))]
        best_cost=ref[0]
        for name,signal in variants:
            if np.array_equal(signal,y):
                continue
            raw=dispatch(c,signal)
            corrected=d.correct(c,raw,tr0)
            if guard(c,ref,corrected,True) and corrected[0]<best_cost-1.e-7:
                selected=name
                c.anchor=(signal,raw)
                best_cost=corrected[0]
    b,local_steps,y=run_rank(c,net,"net_point",return_signals=True)
    tr=tree(c.topology)
    ref=d.tail(c,b,y,recipes,tr)
    best=ref
    chosen,screens=d.select("batched_learned",c,b,y,tr,rank,ck["mu"],ck["sd"],"two")
    for raw,v in chosen:
        candidate=d.tail(c,raw,v,recipes,tr)
        if d.safe(c,ref,candidate) and candidate[0]<best[0]-1.e-7:
            best=candidate
    return c,final(c,posttail(c,best)),len(chosen),int(local_steps),screens,selected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    names=("control","gate","gate_relu")
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data=load_scenario_data(Path(r["path"]))
        assert data.scenario_id==r["scenario_id"]
        builder=d.build_uc_model(data)

        rec=dict(r)
        plans={}
        c0=None
        for arm in (names if i%2==0 else names[::-1]):
            times=[]
            for _ in range(4):
                t=perf_counter()
                dd=load_scenario_data(Path(r["path"]))
                c,w,n,steps,screens,selected=plan(dd,net,recipes,rank,ck,arm)
                times.append(perf_counter()-t)
            if arm in ("control","gate"):
                a=evaluate(data,as_plan(w),model=builder)
                assert not a["infeasibilities"] and np.isclose(a["objective"],w[0],rtol=1.e-10,atol=1.e-4)
                audit=a["max_violation"]
            else:
                audit=None
            rec[arm]=dict(d.metrics(c,w,float(np.median(times[1:]))),local_replays=n,
                          cheap_network_checks=steps,late_screens=screens,audit=audit,selected=selected)
            plans[arm]=w
            c0=c
        for arm in ("gate",):
            u,v=plans[arm],plans[arm+"_relu"]
            assert all(np.allclose(u[j],v[j],rtol=0.,atol=1.e-8) for j in (2,3,4,5))
            rec[arm+"_relu"]["audit"]=rec[arm]["audit"]
        for arm in names:
            diff=plans[arm][2][SL]-plans["control"][2][SL]
            rec[arm]["worse_node_hours"]=int((diff>1.e-8).sum())
            rec[arm]["positive_ens_shift_mwh"]=float(np.maximum(0.,diff).sum()*c0.costs[0])
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,[(a,round(rec[a]["eur"]-rec["control"]["eur"])) for a in ("gate",)],flush=True)
    rep=dict(n=len(rows),selected={a:sum(r["gate"]["selected"]==a for r in rows) for a in ("control","fossil","flex")},max_audit=max(r[a]["audit"] for r in rows for a in names))
    for a,b in (("gate","control"),("gate_relu","gate")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports","cycle_mwh",
                  "worse_node_hours","positive_ens_shift_mwh","local_replays","cheap_network_checks"):
            z=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                  wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()

