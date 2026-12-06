"""Teacher-forced, one-update comparison from the same policy and candidate pool."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

from .joint_contrast import matched_pool
from .joint_dispatch import Grid, decode, dimensions, evaluate, features
from .joint_learning import Contract, Policy, initialize, proposals, realize, train_step
from .scenarios import make_splits


def checked_cost(grid,x,start,u,a):
    ok,cost=evaluate(grid,x,start,decode(grid,x,start,u,a))
    if not ok:
        raise RuntimeError(f"Infeasible plan for {x.id}")
    return cost


def force_best(policy,grid,s,start,x,rng,budget,stream=None):
    """Select by electrical cost, never by distance or by held-out performance."""
    h=policy.embedding(x)
    u,a=policy.action(h)
    incumbent=checked_cost(grid,s,start,u,a)
    candidates=proposals(s.T,u,a,rng,budget*6,True) if stream is None else stream
    pool,decompositions=matched_pool(candidates,u,a,budget)
    costs={k:checked_cost(grid,s,start,v,y) for k,(v,y,_) in pool}
    single=min((k for k,_ in pool if k not in decompositions),key=costs.get,default=None)
    joint=min(decompositions,key=costs.get,default=None)
    threshold=max(1.,.002*abs(incumbent))
    chosen={}
    for arm,k in (("single",single),("joint",joint)):
        if k is None or incumbent-costs[k]<threshold:
            continue
        v,y,kind=dict(pool)[k]
        contract=Contract(s.id,v,y,incumbent-costs[k],costs[k],kind)
        moved,distance=realize(policy,h,u,a,contract)
        vu,ya=moved.action(h)
        value=checked_cost(grid,s,start,vu,ya)
        if (not np.array_equal(vu,v) or not np.allclose(np.clip(ya,0,1),y,rtol=0,atol=1e-8)
            or abs(value-costs[k])>1e-6):
            raise RuntimeError("Update did not realize selected feasible intervention")
        chosen[arm]=(moved,{"local_gain":incumbent-value,"weight_norm":float(np.sqrt(2*distance)),
                           "kind":kind,"bits_changed":int(np.count_nonzero(v!=u)),
                           "quantities_changed":int(np.count_nonzero(np.abs(y-np.clip(a,0,1))>1e-10))})
    log=dict(incumbent=incumbent,candidate_evaluations=len(pool),both="joint" in chosen and "single" in chosen,
             available=sorted(chosen),joint_beats_single=False,strict=False)
    if "joint" in chosen:
        single_cost=costs[single] if single is not None else incumbent
        margin=min(single_cost,incumbent)-costs[joint]
        log.update(joint_beats_single=margin>=threshold, contrast_margin=margin,
                   strict=all(costs[k]>=incumbent-1e-8 for k in decompositions[joint]))
    return chosen,log


def score_holds(pol,grid,holdout,start,design):
    rows={}
    for s in holdout:
        p=pol.predict(grid,s,start[s.id],design[s.id])
        ok,c=evaluate(grid,s,start[s.id],p)
        if not ok:
            raise RuntimeError("Infeasible held-out output")
        rows[s.id]=(c,float(np.sum(p.supplies[-1])))
    return rows


def summarize(rows):
    if not rows:
        return {"pairs":0}
    differences=[r["arms"]["joint"]["holdout_cost"]-r["arms"]["single"]["holdout_cost"] for r in rows]
    villages={}
    for r,d in zip(rows,differences,strict=True):
        villages.setdefault(r["dataset"],[]).append(d)
    m={}
    for arm in ("joint","single"):
        records=[r["arms"][arm] for r in rows]
        m[arm]={k:mean(r[k] for r in records) for k in
                ("local_gain","holdout_delta","holdout_emergency_delta","weight_norm")}
    return dict(pairs=len(rows),joint_wins=sum(d < -1e-6 for d in differences),
                ties=sum(abs(d)<=1e-6 for d in differences),
                mean_joint_minus_single=mean(differences),median_joint_minus_single=median(differences),
                dataset_differences={k:mean(v) for k,v in villages.items()},**m)


def run(out,seeds,budget,starts,probes,test,train=48):
    out.mkdir(parents=True,exist_ok=False)
    grid=Grid(neutral_centered=True)
    records=[]
    started=perf_counter()
    with (out/"episodes.jsonl").open("w",encoding="utf-8") as log, (out/"heldout.jsonl").open("w",encoding="utf-8") as predictions:
        for seed in seeds:
            partitions=make_splits((train,probes,test),seed)
            rng=np.random.default_rng(seed+1)
            soc={s.id:float(rng.uniform(3,27)) for group in partitions.values() for s in group}
            raw={s.id:features(s,soc[s.id]) for group in partitions.values() for s in group}
            training=np.stack([raw[s.id] for s in partitions["train"]])
            mu=training.mean(0)
            std=training.std(0)
            design={i:(x-mu)/np.where(std>1e-8,std,1.) for i,x in raw.items()}
            hold=partitions["test"]
            n,m=dimensions(grid,hold[0])
            for i in range(starts):
                pol=initialize(seed+100+i,len(mu),n,m)
                bi=pol.binary*.1
                co=pol.continuous*.1
                bi[:,-1]=.4
                co[:,-1]=.96
                co[:hold[0].T-1,-1]=.5
                pol=Policy(pol.representation,bi,co)
                for checkpoint in (0,1):
                    if checkpoint:
                        trng=np.random.default_rng(np.random.SeedSequence([seed,i,81]))
                        for j in trng.permutation(train):
                            s=partitions["train"][j]
                            pol,_=train_step(pol,grid,s,soc[s.id],design[s.id],trng,"independent",budget=budget)
                    base=score_holds(pol,grid,hold,soc,design)
                    avg=mean(v[0] for v in base.values())
                    avg_q=mean(v[1] for v in base.values())
                    for j,s in enumerate(partitions["validation"]):
                        prng=np.random.default_rng(np.random.SeedSequence([seed,i,checkpoint,j]))
                        chosen,r=force_best(pol,grid,s,soc[s.id],design[s.id],prng,budget)
                        ident=dict(dataset=seed,initialization=i,checkpoint=checkpoint,probe=s.id,family=s.family)
                        r.update(ident,heldout_baseline=avg,arms={})
                        for arm,(moved,info) in chosen.items():
                            evaluated=score_holds(moved,grid,hold,soc,design)
                            hold_cost=mean(v[0] for v in evaluated.values())
                            r["arms"][arm]=dict(info,holdout_cost=hold_cost,holdout_delta=hold_cost-avg,
                                                holdout_emergency_delta=mean(v[1] for v in evaluated.values())-avg_q)
                            for key,(c,e) in evaluated.items():
                                predictions.write(json.dumps(dict(ident,arm=arm,id=key,baseline_cost=base[key][0],
                                                                 cost=c,emergency=e))+"\n")
                        records.append(r)
                        log.write(json.dumps(r)+"\n")
            print(f"dataset {seed} completed; total episodes {len(records)}",flush=True)
    paired=[r for r in records if r["both"]]
    solo=[r for r in records if r["available"]==["joint"]]
    summary=dict(seeds=seeds,starts=starts,train=train,probes=probes,heldout=test,budget=budget,
                 episodes=len(records),availability=dict(Counter("+".join(r["available"]) or "none" for r in records)),
                 candidate_evaluations=sum(r["candidate_evaluations"] for r in records),
                 pairs=summarize(paired),joint_dominates=summarize([r for r in paired if r["joint_beats_single"]]),
                 other_pairs=summarize([r for r in paired if not r["joint_beats_single"]]),
                 mixed_joint=summarize([r for r in paired if r["arms"]["joint"]["bits_changed"] and
                                        r["arms"]["joint"]["quantities_changed"]]),
                 warm=summarize([r for r in paired if r["checkpoint"]==0]),
                 trained=summarize([r for r in paired if r["checkpoint"]==1]),
                 joint_only=dict(n=len(solo),mean_delta=mean(r["arms"]["joint"]["holdout_delta"] for r in solo) if solo else None),
                 elapsed_s=perf_counter()-started)
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[1041,1183,1277,1361,1493])
    p.add_argument("--budget",type=int,default=60)
    p.add_argument("--starts",type=int,default=3)
    p.add_argument("--probes",type=int,default=24)
    p.add_argument("--test",type=int,default=32)
    a=p.parse_args()
    if min(a.starts,a.probes,a.test)<1 or a.budget<3:
        p.error("Positive sizes and a budget of at least three required")
    s=run(a.out,a.seeds,a.budget,a.starts,a.probes,a.test)
    print(json.dumps({k:s[k] for k in ("episodes","pairs","joint_dominates","elapsed_s")},indent=2))


if __name__=="__main__":
    main()

