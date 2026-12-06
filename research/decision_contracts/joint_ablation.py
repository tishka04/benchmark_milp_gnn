"""Isolate the value of joint moves under a common multi-scenario acceptance rule."""
import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from .joint_consensus import describe,outcome,propose_updates,select_support,warm_policy
from .joint_dispatch import Grid,features
from .scenarios import make_splits


MODES=("isolated","mixed","masked")


def statistics(rows):
    by={}
    for mode in MODES:
        by[mode]={key:mean(r["arms"][mode][key] for r in rows) for key in
                  ("cost","emergency","updates","joint_updates","evaluations","train_s")}
    savings=by["isolated"]["cost"]-by["mixed"]["cost"]
    return dict(arms=by,mixed_wins=sum(r["arms"]["mixed"]["cost"]<r["arms"]["isolated"]["cost"]-1e-7 for r in rows),
                isolated_wins=sum(r["arms"]["mixed"]["cost"]>r["arms"]["isolated"]["cost"]+1e-7 for r in rows),
                savings_eur=savings,pct_savings=100*savings/max(1.,by["isolated"]["cost"]))


def evaluate_modes(pol,grid,s,soc,z,support,random_seed,modes=MODES):
    # Same generator/input for mixed & masked at a fixed state; independent
    # RNG objects ensure nothing reuses draws from an earlier arm.
    return {m:propose_updates(pol,grid,s,soc,z,support,np.random.default_rng(random_seed),
                              candidate_mode=m) for m in modes}


def run(out,seeds,starts,epochs,train_n=40,probe_n=16,test_n=32):
    grid=Grid(neutral_centered=True)
    out.mkdir(parents=True,exist_ok=False)
    time=perf_counter()
    runs=[]
    probes=[]
    with (out/"episodes.jsonl").open("w",encoding="utf-8") as file, (out/"steps.jsonl").open("w",encoding="utf-8") as log:
        for seed in seeds:
            data=make_splits((train_n,probe_n,test_n),seed)
            train,pivot,test=data["train"],data["validation"],data["test"]
            rng=np.random.default_rng(seed+1)
            soc={s.id:float(rng.uniform(3,27)) for group in data.values() for s in group}
            raw={s.id:features(s,soc[s.id]) for group in data.values() for s in group}
            X=np.stack([raw[s.id] for s in train])
            mu,std=X.mean(0),X.std(0)
            z={i:(a-mu)/np.where(std>1e-8,std,1.) for i,a in raw.items()}
            neighbor={s.id:select_support(s,train,z,5) for s in (*train,*pivot)}
            for i in range(starts):
                pol=warm_policy(seed+100+i,grid,train,len(mu))
                baseline=outcome(pol,grid,test,soc,z)
                ident=dict(dataset=seed,initialization=i)
                for j,s in enumerate(pivot):
                    rs=np.random.SeedSequence([seed,77,i,j])
                    choices=evaluate_modes(pol,grid,s,soc,z,neighbor[s.id],rs)
                    item=dict(ident,source=s.id,baseline=baseline,arms={})
                    for mode,(a,meta) in choices.items():
                        update=a["consensus"]
                        item["arms"][mode]=dict(describe(update),**meta,
                                                **(outcome(update.policy,grid,test,soc,z) if update else baseline))
                    probes.append(item)
                    file.write(json.dumps(item)+"\n")
                orders=[np.random.default_rng(np.random.SeedSequence([seed,i,e])).permutation(train_n)
                        for e in range(epochs)]
                run_row=dict(ident,baseline=baseline,arms={})
                for mode in MODES:
                    timer=perf_counter()
                    p=pol
                    accepted=evaluations=joint=source_evals=0
                    for e,order in enumerate(orders):
                        for j,sidx in enumerate(order):
                            s=train[sidx]
                            rs=np.random.SeedSequence([seed,i,e,j,199])
                            choices,meta=evaluate_modes(p,grid,s,soc,z,neighbor[s.id],rs,(mode,))[mode]
                            update=choices["consensus"]
                            if update:
                                p=update.policy
                                accepted+=1
                                joint+=int(update.kind!="single")
                            evaluations+=meta["evaluations"]
                            source_evals+=meta["source_candidates"]
                            log.write(json.dumps(dict(ident,epoch=e,arm=mode,source=s.id,**meta,
                                                      **describe(update)))+"\n")
                    outcome_test=outcome(p,grid,test,soc,z)
                    run_row["arms"][mode]=dict(**outcome_test,updates=accepted,joint_updates=joint,
                                                evaluations=evaluations,source_evals=source_evals,
                                                train_s=perf_counter()-timer)
                    np.savez_compressed(out/f"{seed}_{i}_{mode}.npz",representation=p.representation,
                                        binary=p.binary,continuous=p.continuous,mean=mu,scale=std)
                runs.append(run_row)
            print(f"dataset {seed} completed",flush=True)
    details={}
    for mode in MODES:
        a=[x["arms"][mode] for x in probes]
        details[mode]=dict(cost_delta=mean(x["arms"][mode]["cost"]-x["baseline"]["cost"] for x in probes),
                           updates=sum(r["rank"] is not None for r in a),
                           joint_updates=sum(r["kind"] not in (None,"single") for r in a))
    groups=[x for x in probes if x["arms"]["mixed"]["kind"] not in (None,"single")]
    summary=dict(seeds=seeds,starts=starts,epochs=epochs,test_per_seed=test_n,
                 training=statistics(runs),by_dataset={k:statistics([a for a in runs if a["dataset"]==k])
                                                       for k in seeds},
                 initial=dict(n=len(probes),arms=details,
                              mixed_group_selected=len(groups),
                              group_vs_masked=mean(x["arms"]["mixed"]["cost"]-x["arms"]["masked"]["cost"]
                                                   for x in groups) if groups else None),
                 runs=runs,elapsed_s=perf_counter()-time)
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps({k:summary[k] for k in ("training","initial","elapsed_s")},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[2111,2237,2357,2473,2593])
    p.add_argument("--starts",type=int,default=3)
    p.add_argument("--epochs",type=int,default=2)
    a=p.parse_args()
    if a.starts<1 or a.epochs<1:
        p.error("Positive starts and epochs required")
    run(a.out,a.seeds,a.starts,a.epochs)


if __name__=="__main__":
    main()

