"""Validate the same prospective contract update on several training scenarios."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from .joint_contrast import matched_pool
from .joint_dispatch import Grid, dimensions, features
from .joint_learning import Contract, Policy, initialize, proposals, realize
from .joint_transfer import checked_cost, score_holds
from .scenarios import make_splits


ARMS=("local","local_gate","consensus")


@dataclass(frozen=True)
class Update:
    rank: int
    policy: Policy
    gain: float
    support: tuple[float,...]
    kind: str

    def passes(self,threshold=1.):
        return sum(x>=threshold for x in self.support)>len(self.support)//2 and mean(self.support)>0


def choose(options):
    local=options[0] if options else None
    eligible=[v for v in options if v.passes()]
    best=max(eligible,key=lambda v:(mean(v.support),v.gain,-v.rank),default=None)
    return dict(local=local,local_gate=local if local and local.passes() else None,consensus=best)


def select_support(source,train,design,count):
    """Use one scenario per base profile, excluding the source's noisy siblings."""
    def base(s):
        return s.id.rsplit(":",1)[0]
    z=design[source.id]
    order=sorted(train,key=lambda s:(float(np.sum((design[s.id]-z)**2)),s.id))
    seen={base(source)}
    picked=[]
    for s in order:
        if base(s) in seen:
            continue
        seen.add(base(s))
        picked.append(s)
        if len(picked)==count:
            return tuple(picked)
    raise ValueError("Not enough distinct training profiles for support")


def propose_updates(pol,grid,source,soc,design,support,rng,budget=40,shortlist=6,candidate_mode="mixed"):
    if candidate_mode not in ("mixed","isolated","masked"):
        raise ValueError("Invalid candidate mode")
    if any(s.id==source.id for s in support) or not support:
        raise ValueError("Support must be nonempty and exclude source")
    h=pol.embedding(design[source.id])
    u,a=pol.action(h)
    incumbent=checked_cost(grid,source,soc[source.id],u,a)
    cand=proposals(source.T,u,a,rng,budget*6,candidate_mode!="isolated")
    pool,groups=matched_pool(cand,u,a,budget)
    ranked=[]
    for key,(v,y,kind) in pool:
        cost=checked_cost(grid,source,soc[source.id],v,y)
        if candidate_mode=="masked" and key in groups:
            continue
        if incumbent-cost>=max(1.,.002*abs(incumbent)):
            ranked.append((cost,v,y,kind,key in groups))
    ranked.sort(key=lambda t:t[0])
    def test_cost(model,s):
        return checked_cost(grid,s,soc[s.id],*model.action(model.embedding(design[s.id])))
    baseline={s.id:test_cost(pol,s) for s in support}
    options=[]
    for i,(cost,v,y,kind,joint) in enumerate(ranked[:shortlist]):
        target=Contract(source.id,v,y,incumbent-cost,cost,kind)
        moved,_=realize(pol,h,u,a,target)
        vu,ya=moved.action(h)
        actual=checked_cost(grid,source,soc[source.id],vu,ya)
        if (not np.array_equal(vu,v) or not np.allclose(np.clip(ya,0,1),y,rtol=0,atol=1e-8)
            or abs(actual-cost)>1e-6):
            raise RuntimeError("Source update did not realize its candidate")
        gains=tuple(baseline[s.id]-test_cost(moved,s) for s in support)
        options.append(Update(i,moved,incumbent-actual,gains,kind if joint else "single"))
    count=len(pool)+1+len(support)+len(options)*(1+len(support))
    info=dict(evaluations=count,source_candidates=len(pool),projected=len(options),
              supporting_ids=[s.id for s in support],source_joint_candidates=len(groups),joint_candidates=sum(o.kind!="single" for o in options))
    return choose(options),info


def warm_policy(seed,grid,cases,width):
    bits,controls=dimensions(grid,cases[0])
    raw=initialize(seed,width,bits,controls)
    bi=raw.binary*.1
    co=raw.continuous*.1
    bi[:,-1]=.4
    co[:,-1]=.96
    co[:cases[0].T-1,-1]=.5
    return Policy(raw.representation,bi,co)


def describe(chosen):
    if chosen is None:
        return dict(rank=None,local_gain=0.,support_gain=0.,support_wins=0,kind=None)
    return dict(rank=chosen.rank,local_gain=chosen.gain,support_gain=mean(chosen.support),
                support_wins=sum(x>=1. for x in chosen.support),kind=chosen.kind)


def outcome(pol,grid,test,soc,design):
    raw=score_holds(pol,grid,test,soc,design)
    return dict(cost=mean(x[0] for x in raw.values()),emergency=mean(x[1] for x in raw.values()))


def summarize(episodes):
    base=mean(x["baseline"]["cost"] for x in episodes)
    def by_arm(m):
        return dict(mean_delta=mean(x["arms"][m]["cost"]-x["baseline"]["cost"] for x in episodes),
                    updates=sum(x["arms"][m]["rank"] is not None for x in episodes),
                    joint_updates=sum(x["arms"][m]["kind"] not in (None,"single") for x in episodes))
    return dict(n=len(episodes),baseline=base,arms={m:by_arm(m) for m in ARMS},
                consensus_wins=sum(x["arms"]["consensus"]["cost"]<x["arms"]["local"]["cost"]-1e-7 for x in episodes),
                consensus_losses=sum(x["arms"]["consensus"]["cost"]>x["arms"]["local"]["cost"]+1e-7 for x in episodes))


def run(out,seeds,starts,epochs,probes=16,train_count=40,test_count=32):
    grid=Grid(neutral_centered=True)
    out.mkdir(parents=True,exist_ok=False)
    episode_rows=[]
    trained=[]
    t0=perf_counter()
    with (out/"episodes.jsonl").open("w",encoding="utf-8") as file, (out/"training_steps.jsonl").open("w",encoding="utf-8") as log:
        for seed in seeds:
            data=make_splits((train_count,probes,test_count),seed)
            train,pivot,test=data["train"],data["validation"],data["test"]
            rng=np.random.default_rng(seed+1)
            soc={s.id:float(rng.uniform(3,27)) for group in data.values() for s in group}
            raw={s.id:features(s,soc[s.id]) for group in data.values() for s in group}
            X=np.stack([raw[s.id] for s in train])
            mu,std=X.mean(0),X.std(0)
            design={i:(z-mu)/np.where(std>1e-8,std,1.) for i,z in raw.items()}
            neighbors={s.id:select_support(s,train,design,5) for s in (*train,*pivot)}
            for i in range(starts):
                pol=warm_policy(seed+100+i,grid,train,len(mu))
                baseline=outcome(pol,grid,test,soc,design)
                for j,s in enumerate(pivot):
                    g=np.random.default_rng(np.random.SeedSequence([seed,i,981,j]))
                    arms,stats=propose_updates(pol,grid,s,soc,design,neighbors[s.id],g)
                    row=dict(dataset=seed,initialization=i,source=s.id,baseline=baseline,stats=stats,
                             arms={m:dict(describe(choice),**(outcome(choice.policy,grid,test,soc,design)
                                                               if choice else baseline))
                                   for m,choice in arms.items()})
                    episode_rows.append(row)
                    file.write(json.dumps(row)+"\n")
                orders=[np.random.default_rng(np.random.SeedSequence([seed,i,e])).permutation(len(train))
                        for e in range(epochs)]
                run_row=dict(dataset=seed,initialization=i,baseline=baseline,arms={})
                for m in ARMS:
                    p=pol
                    accepted=evaluations=joint=0
                    timer=perf_counter()
                    for e,order in enumerate(orders):
                        for step,j in enumerate(order):
                            s=train[j]
                            g=np.random.default_rng(np.random.SeedSequence([seed,i,e,step,199]))
                            arms,stats=propose_updates(p,grid,s,soc,design,neighbors[s.id],g)
                            info=describe(arms[m])
                            if arms[m] is not None:
                                p=arms[m].policy
                                accepted+=1
                                joint+=int(arms[m].kind!="single")
                            evaluations+=stats["evaluations"]
                            log.write(json.dumps(dict(dataset=seed,initialization=i,epoch=e,arm=m,
                                                      source=s.id,**info,**stats))+"\n")
                    run_row["arms"][m]=dict(outcome(p,grid,test,soc,design),updates=accepted,
                                             joint_updates=joint,evaluations=evaluations,
                                             train_s=perf_counter()-timer)
                trained.append(run_row)
            print(f"dataset {seed} completed",flush=True)
    summary=dict(seeds=seeds,starts=starts,epochs=epochs,holdout_per_dataset=test_count,
                 paired=summarize(episode_rows),trained=trained,elapsed_s=perf_counter()-t0)
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps({k:summary[k] for k in ("paired","elapsed_s")},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[1523,1637,1741,1871,1993])
    p.add_argument("--starts",type=int,default=3)
    p.add_argument("--epochs",type=int,default=2)
    a=p.parse_args()
    if a.starts<1 or a.epochs<1:
        p.error("Positive starts and epochs required")
    run(a.out,a.seeds,a.starts,a.epochs)


if __name__=="__main__":
    main()

