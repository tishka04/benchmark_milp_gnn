"""Reproducible common-bank training, matched one-step comparison and frozen test."""
import argparse
from collections import Counter, deque
from dataclasses import asdict, replace
import itertools
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from .bank import Candidate, build_candidate_bank, context
from .online import MODES
from .qp import trace
from .scenarios import make_splits, normalize
from .threshold import Network
from .trainer import Config, VARIANTS, initialize, step
from .uc import Problem, two_periods


PRESETS={"smoke": (16,8,8,1), "pilot": (64,16,32,3), "main": (400,100,200,5)}


def micro():
    p,x=two_periods()
    token=context(p,x)
    bank=tuple(Candidate(token,p.evaluate_schedule(x,b))
               for b in itertools.product((0,1),repeat=2))
    n=Network(np.array([[0.,-.2]]),np.array([[2.,-1.],[2.,-1.]]))
    proposal,log=step(n,p,x,np.array([1.]),bank,[],"full")
    return {"costs":{str(c.witness.schedule):c.witness.cost for c in bank},
            "reference":asdict(p.solve_reference(x)),
            "step":log,"weights_before":n.first.tolist(),"weights_after":proposal.first.tolist(),
            "unchanged_output_weights":bool(np.array_equal(n.second,proposal.second))}


def evaluate(problem,net,cases,refs,feats):
    start=perf_counter()
    out=[]
    lp_s=0.
    for i,x in enumerate(cases):
        _,u=net.trace(feats[x.id])
        timer=perf_counter()
        w=problem.evaluate_schedule(x,u)
        lp_s+=perf_counter()-timer
        r=refs[x.id]
        gap=(w.cost-r.objective)/max(1.,abs(r.objective)) if r.certified else None
        if gap is not None and gap< -1e-7:
            raise RuntimeError("Feasible solution below certified optimum")
        out.append(dict(id=x.id, family=x.family,cost=w.cost,emergency_mwh=sum(w.emergency),
                        gap=None if gap is None else max(0.,gap), schedule=u,
                        ref=asdict(r)))
    gaps=np.asarray([r["gap"] for r in out if r["gap"] is not None])
    stats={"n":len(out),"certified":int(len(gaps)),
           "mean_cost":float(np.mean([r["cost"] for r in out])),
           "mean_emergency_mwh":float(np.mean([r["emergency_mwh"] for r in out])),
           "mean_gap":float(np.mean(gaps)) if len(gaps) else None,
           "gap_quantiles":dict(zip(("p50","p90","p95"),map(float,np.quantile(gaps,[.5,.9,.95])))) if len(gaps) else None,
           "within":{str(k):float(np.mean(gaps<=k+1e-10)) for k in (.01,.05,.10)} if len(gaps) else {},
           "lp":len(out),"lp_s":lp_s,"inference_s":perf_counter()-start}
    return stats,out


def run(preset, out, *, seed=321, epochs=2, sizes=None, cfg=Config(), bank_size=32, adaptive=False):
    methods=VARIANTS+MODES if adaptive else VARIANTS
    sizes=PRESETS[preset] if sizes is None else sizes
    path=Path(out)
    path.mkdir(parents=True,exist_ok=False)
    problem=Problem()
    sets=make_splits(sizes[:3],seed)
    mean,scale=normalize(sets["train"])
    feats={x.id:(x.features()-mean)/scale for group in sets.values() for x in group}
    data={"preset":preset,"sizes":sizes,"epochs":epochs,"seed":seed,"config":asdict(cfg),
          "bank_size":bank_size,"scenarios":{k:[asdict(x) for x in v] for k,v in sets.items()},
          "normalization":{"mean":mean.tolist(),"scale":scale.tolist()}}
    (path/"dataset.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    timer=perf_counter()
    rng=np.random.default_rng(seed+1)
    banks={x.id:build_candidate_bank(problem,x,rng,bank_size) for x in sets["train"]}
    bank_s=perf_counter()-timer
    (path/"banks.json").write_text(json.dumps({i:[asdict(w) for w in seq]
                                              for i,seq in banks.items()},indent=2,
                                              default=lambda o:o.item()),encoding="utf-8")
    timer=perf_counter()
    refs={x.id:problem.solve_reference(x) for key in ("validation","test") for x in sets[key]}
    ref_s=perf_counter()-timer
    summary={"configuration":{k:v for k,v in data.items() if k not in ("scenarios","normalization")},
             "shared_bank":{"lp":sum(map(len,banks.values())), "s":bank_s},
             "reference":{"milp":len(refs),"validation_lp":sum(r.schedule is not None for r in refs.values()),"s":ref_s},
             "runs":[],"one_step":[]}
    train=sets["train"]
    val,test=sets["validation"],sets["test"]
    rng=np.random.default_rng(seed+2)
    with (path/"steps.jsonl").open("w",encoding="utf-8") as logs, (path/"predictions.jsonl").open("w",encoding="utf-8") as pred:
        for i in range(sizes[3]):
            nseed=seed+100+i
            n0=initialize(nseed)
            orders=[rng.permutation(len(train)) for _ in range(epochs)]
            for ex in train[:min(5,len(train))]:
                guard=[(x.id,trace(n0,feats[x.id])) for x in train if x.id!=ex.id][:cfg.replay]
                before,_=evaluate(problem,n0,val,refs,feats)
                for method in methods:
                    n,one=step(n0,problem,ex,feats[ex.id],banks[ex.id],guard,method,cfg)
                    after,_=evaluate(problem,n,val,refs,feats)
                    one.update(seed=nseed,unprotected_mean_cost_change=after["mean_cost"]-before["mean_cost"],
                               unprotected_evaluation_lp=before["lp"]+after["lp"],
                               unprotected_evaluation_s=before["inference_s"]+after["inference_s"])
                    summary["one_step"].append(one)
            for method in methods:
                timer=perf_counter()
                n=n0
                seen=deque(maxlen=cfg.replay+1)
                steps=[]
                curve=[]
                for epoch,order in enumerate(orders):
                    for j in order:
                        x=train[j]
                        guard=[(z.id,trace(n,feats[z.id])) for z in reversed(seen) if z.id!=x.id][:cfg.replay]
                        n,log=step(n,problem,x,feats[x.id],banks[x.id],guard,method,cfg)
                        log.update(seed=nseed,epoch=epoch,elapsed_s=perf_counter()-timer)
                        logs.write(json.dumps(log)+"\n")
                        steps.append(log)
                        if x in seen:
                            seen.remove(x)
                        seen.append(x)
                    q,_=evaluate(problem,n,val,refs,feats)
                    curve.append(dict(epoch=epoch+1,steps=len(steps),wall_s=perf_counter()-timer,
                                      wall_with_bank_s=perf_counter()-timer+bank_s,validation=q))
                training_s=perf_counter()-timer
                tstats,items=evaluate(problem,n,test,refs,feats)
                for row in items:
                    pred.write(json.dumps(dict(row,method=method,seed=nseed))+"\n")
                np.savez_compressed(path/f"model_{nseed}_{method}.npz",first=n.first,second=n.second,
                                    mean=mean,scale=scale)
                accepted=[l for l in steps if l["accepted"]]
                reasons=Counter()
                for l in steps:
                    reasons.update(l["rejected"])
                result=dict(seed=nseed,method=method, training_s=training_s,
                            training_with_bank_s=training_s+(0 if method in MODES or method=="frozen" else bank_s), steps=len(steps),
                            contract_available_steps=sum(l["contracts"]>0 for l in steps),
                            accepted=len(accepted),hidden_changed=sum(l["hidden_changed"]>0 for l in accepted),
                            median_parameter_cost=median(l["parameter_cost"] for l in accepted) if accepted else None,
                            max_gain_certificate_error=max((abs(l["gain"]-l["announced_gain"]) for l in accepted),default=None),
                            counters={k:sum(l[k] for l in steps) for k in ("lp","lp_s","online_lp","online_lp_s","qp","qp_s","bound_s","verify_s","bank_reads")},
                            rejected=dict(reasons),curve=curve,test=tstats)
                summary["runs"].append(result)
                if tstats["mean_gap"] is None:
                    print(f"{nseed} {method}: no certified reference",flush=True)
                    continue
                print(f"{nseed} {method:14s} test gap={tstats['mean_gap']:.4f} accepted={len(accepted)} train={training_s:.2f}s",flush=True)
    (path/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset",choices=PRESETS,default="smoke")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--seed",type=int,default=321)
    parser.add_argument("--epochs",type=int,default=2)
    parser.add_argument("--config", type=Path, help="Override preset budgets from JSON")
    parser.add_argument("--micro",action="store_true")
    parser.add_argument("--adaptive",action="store_true",help="Include the two budgeted online generators")
    args=parser.parse_args()
    if args.micro:
        print(json.dumps(micro(),indent=2))
        return
    if args.out is None:
        parser.error("--out is required (new output directory)")
    if args.epochs<1:
        parser.error("--epochs must be positive")
    opts=json.loads(args.config.read_text(encoding="utf-8-sig")) if args.config else {}
    run(args.preset,args.out,seed=args.seed,epochs=args.epochs,
        cfg=replace(Config(),**opts.pop("projection",{})),adaptive=args.adaptive,**opts)


if __name__=="__main__":
    main()

