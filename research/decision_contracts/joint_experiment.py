"""Run a solver-free training and inference loop, then benchmark separately."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .joint_dispatch import Grid, dimensions, evaluate, features
from .joint_learning import MATCHED, METHODS, Policy, initialize, train_step
from .scenarios import make_splits


PRESETS={"smoke":(16,8,8,1,2),"pilot":(64,16,32,3,3)}


def run(preset,where,seed=511,budget=40,no_reference=False,warm=False,contrast=False):
    train_n,val_n,test_n,seeds,epochs=PRESETS[preset]
    splits=make_splits((train_n,val_n,test_n),seed)
    grid=Grid(neutral_centered=warm)
    rng=np.random.default_rng(seed+1)
    start={s.id:float(rng.uniform(3,27)) for group in splits.values() for s in group}
    raw={s.id:features(s,start[s.id]) for group in splits.values() for s in group}
    X=np.stack([raw[s.id] for s in splits["train"]])
    mu=X.mean(0)
    scale=np.where(X.std(0)>1e-8,X.std(0),1.)
    Xs={i:(a-mu)/scale for i,a in raw.items()}
    where.mkdir(parents=True,exist_ok=False)
    (where/"scenarios.json").write_text(json.dumps({k:[dict(asdict(s),soc0=start[s.id]) for s in ss]
                                                   for k,ss in splits.items()},indent=2),encoding="utf-8")
    n,m=dimensions(grid,splits["train"][0])
    records=[]
    predictions=[]
    def assess(pol,ss):
        out=[]
        timer=perf_counter()
        for s in ss:
            point=perf_counter()
            q=pol.predict(grid,s,start[s.id],Xs[s.id])
            predict_s=perf_counter()-point
            ok,c=evaluate(grid,s,start[s.id],q)
            out.append(dict(id=s.id,feasible=bool(ok),cost=c,inference_s=predict_s,
                            emergency_mwh=float(np.sum(q.supplies[-1])),cycled_mwh=float(np.sum(q.discharge))))
        return out,perf_counter()-timer
    with (where/"steps.jsonl").open("w",encoding="utf-8") as events:
        for i in range(seeds):
            init=initialize(seed+100+i,len(mu),n,m)
            if warm:
                # A non-oracle starting policy: all groups on, prioritize using
                # available renewables, no initial storage arbitrage.
                bi=init.binary*.1
                co=init.continuous*.1
                bi[:,-1]=.4
                co[:,-1]=.96
                co[:splits["train"][0].T-1,-1]=.5
                init=Policy(init.representation,bi,co)
            order=[np.random.default_rng(seed+2+i*100+j).permutation(train_n) for j in range(epochs)]
            for method in (("frozen",)+MATCHED if contrast else METHODS):
                pol=init
                t0=perf_counter()
                totals=dict(accepted=0,candidate_evaluations=0,projections=0,accepted_joint=0,improving_group=0,passed_contrast=0,strict_coalitions=0,accepted_strict=0)
                for e,perm in enumerate(order):
                    for step,j in enumerate(perm):
                        s=splits["train"][j]
                        random=np.random.default_rng(np.random.SeedSequence([seed,i,e,step]))
                        pol,info=train_step(pol,grid,s,start[s.id],Xs[s.id],random,method,budget=budget)
                        for k in ("accepted","candidate_evaluations","projections"):
                            totals[k]+=int(info[k])
                        for k in ("improving_group","passed_contrast","strict_coalitions"):
                            totals[k]+=int(info.get(k,0))
                        totals["accepted_strict"]+=int(info.get("strict_coalition",False))
                        if info["accepted"] and info["kind"] not in ("bit","quantity"):
                            totals["accepted_joint"]+=1
                        events.write(json.dumps(dict(info,seed=seed+100+i,epoch=e))+"\n")
                elapsed=perf_counter()-t0
                val,_=assess(pol,splits["validation"])
                test,_=assess(pol,splits["test"])
                records.append(dict(seed=seed+100+i,method=method,training_s=elapsed,
                                    mean_validation_cost=float(np.mean([x["cost"] for x in val if x["feasible"]])),
                                    **totals))
                predictions.extend(dict(x,seed=seed+100+i,method=method) for x in test)
                np.savez_compressed(where/f"{i}_{method}.npz",representation=pol.representation,
                                    binary=pol.binary,continuous=pol.continuous,mean=mu,scale=scale)
                print(f"{seed+100+i} {method} train={elapsed:.2f}s accepted={totals['accepted']}",flush=True)
    ref_time=0.
    refs={}
    # Solvers are deliberately imported and called only after every prediction is frozen.
    if not no_reference:
        from .joint_reference import reference
        at=perf_counter()
        refs={s.id:reference(grid,s,start[s.id],time_limit=30) for s in splits["test"]}
        ref_time=perf_counter()-at
    for p in predictions:
        r=refs.get(p["id"])
        p.update(reference=asdict(r) if r else None,gap=None)
        if r and r.certified and p["feasible"]:
            delta=(p["cost"]-r.objective)/max(1.,abs(r.objective))
            if delta < -1e-6:
                raise RuntimeError("Predicted cost below certified optimum")
            p["gap"]=max(0.,delta)
    for r in records:
        group=[p for p in predictions if p["seed"]==r["seed"] and p["method"]==r["method"]]
        gaps=[p["gap"] for p in group if p["gap"] is not None]
        r.update(feasible=float(np.mean([p["feasible"] for p in group])),
                 test_cost=float(np.mean([p["cost"] for p in group if p["feasible"]])),
                 test_gap=float(np.mean(gaps)) if gaps else None,
                 median_gap=float(np.median(gaps)) if gaps else None,
                 mean_regret=float(np.mean([p["cost"]-p["reference"]["objective"] for p in group if p["gap"] is not None])) if gaps else None,
                 portfolio_gap=(sum(p["cost"]-p["reference"]["objective"] for p in group if p["gap"] is not None)/max(1.,sum(p["reference"]["objective"] for p in group if p["gap"] is not None))) if gaps else None,
                 within_5=float(np.mean(np.asarray(gaps)<=.05)) if gaps else None,
                 mean_emergency_mwh=float(np.mean([p["emergency_mwh"] for p in group])),
                 mean_cycle_mwh=float(np.mean([p["cycled_mwh"] for p in group])),
                 median_predict_ms=float(1000*np.median([p["inference_s"] for p in group])))
    with (where/"predictions.jsonl").open("w",encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p)+"\n")
    summary=dict(preset=preset,seed=seed,budget=budget,warm=warm,contrast=contrast,reference_s=ref_time,
                 certified=sum(r.certified for r in refs.values()),runs=records)
    (where/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset",choices=PRESETS,default="smoke")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=511)
    p.add_argument("--budget",type=int,default=40)
    p.add_argument("--no-reference",action="store_true")
    p.add_argument("--warm",action="store_true",help="Physics-inspired initialization, no optimal schedules")
    p.add_argument("--contrast",action="store_true",help="Matched pool: filter joint candidates against isolated moves")
    a=p.parse_args()
    if a.budget<1:
        p.error("--budget must be positive")
    run(a.preset,a.out,a.seed,a.budget,a.no_reference,a.warm,a.contrast)


if __name__=="__main__":
    main()

