"""Contract selection, bounded trace search and guarded online updates."""
from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .bank import context, make_contract
from .contracts import conjunction
from .online import MODES, online_bank
from .qp import lower_bound, realize_plan, trace
from .threshold import Network, internal_plans


VARIANTS=("frozen","single_target","frozen_hidden","full")


@dataclass(frozen=True)
class Config:
    max_contracts: int=8
    qp_budget: int=16
    radius: int=2
    replay: int=4
    margin: float=.1
    online_budget: int=32


def initialize(seed,n_in=18,n_hidden=8,n_out=12):
    r=np.random.default_rng(seed)
    return Network(r.normal(0,.35,(n_hidden,n_in+1)),
                   r.normal(0,.35,(n_out,n_hidden+1)))


def step(net,problem,scenario,features,bank,protected,method,cfg=Config()):
    if method not in VARIANTS + MODES:
        raise ValueError(method)
    wall=perf_counter()
    T=trace(net,features)
    timer=perf_counter()
    incumbent=problem.evaluate_schedule(scenario,T.u)
    stats=dict(id=scenario.id, method=method,before=incumbent.cost,
               after=incumbent.cost, contracts=0, plans=0, qp=0,
               gain=0., announced_gain=None, accepted=False,
               lp=1,lp_s=perf_counter()-timer,bound_s=0.,qp_s=0.,verify_s=0.,
               online_lp=0, online_lp_s=0., rejected={}, anchor_ids=[i for i,_ in protected], bank_reads=0,
               hidden_before=T.h, schedule_before=T.u)
    def finish(p):
        stats["step_s"]=perf_counter()-wall
        return p,stats
    if method=="frozen":
        return finish(net)
    token=context(problem,scenario)
    contracts=[]
    if method in MODES:
        timer=perf_counter()
        bank=online_bank(problem,scenario,T.u,method,cfg.online_budget)
        stats["online_lp_s"]=perf_counter()-timer
        stats["online_lp"]=len(bank)
    else:
        stats["bank_reads"]=len(bank)
    threshold=max(1.,.005*abs(incumbent.cost))
    for c in bank:
        elem=make_contract(c,incumbent,token)
        if elem.gain>=threshold:
            contracts.append(elem)
    contracts.sort(key=lambda c:(-c.gain,c.target))
    contracts=contracts[:cfg.max_contracts]
    stats["contracts"]=len(contracts)
    if method=="single_target":
        contracts=contracts[:1]
    hard_freeze=method=="frozen_hidden"
    H=[T.h] if hard_freeze else tuple(internal_plans(T.h,radius=cfg.radius,limit=2**len(T.h)))
    timer=perf_counter()
    plans=sorted((lower_bound(net,T,h,c.target,cfg.margin),-c.gain,h,c.target,c)
                 for c in contracts for h in H)
    stats["bound_s"]=perf_counter()-timer
    stats["plans"]=len(plans)
    counts=Counter()
    best=None
    for _,_,h,u,c in plans[:cfg.qp_budget]:
        timer=perf_counter()
        proposed,dist,status=realize_plan(net,T,h,u,protected,cfg.margin,hard_freeze)
        stats["qp"]+=1
        stats["qp_s"]+=perf_counter()-timer
        if proposed is None:
            counts[status]+=1
            continue
        timer=perf_counter()
        w=c.candidate.witness
        gain=incumbent.cost-w.cost
        valid=(problem.validate(scenario,w) and abs(gain-c.gain)<1e-6 and gain>=threshold)
        stats["verify_s"]+=perf_counter()-timer
        if not valid:
            counts["electrical_validation"]+=1
            continue
        key=(dist,-gain,h,u)
        if best is None or key<best[0]:
            best=(key,proposed,c,gain)
    stats["rejected"]=dict(counts)
    if best is None:
        return finish(net)
    (dist,_,h,u),proposed,c,gain=best
    # Collapse the requests of every output into a single set of hidden obligations.
    # An obligation is identified by its example, layer and unit, not by its branch.
    provenance={}
    for _ in u:
        provenance=conjunction(provenance,{(scenario.id,"hidden",j): b for j,b in enumerate(h)})
        if provenance is None:
            raise RuntimeError("Inconsistent trace obligations")
    stats.update(after=c.candidate.witness.cost,gain=gain,announced_gain=c.gain,
                 accepted=True,parameter_cost=dist,hidden_after=h,schedule_after=u,
                 obligation_ids=list(provenance),
                 benefit_id=c.benefit_id,changes=c.changes,preserves=c.preserves,
                 hidden_changed=sum(a!=b for a,b in zip(T.h,h,strict=True)))
    return finish(proposed)

