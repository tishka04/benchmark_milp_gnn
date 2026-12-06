"""Can fixed V5 commitments beat the rule without worsening its service?"""
import argparse,json
from pathlib import Path
import numpy as np
import torch

from .coupled_extreme_guarded import hard_grid,twin
from .coupled_coverage_benchmark import case,prep,vec,Plan,forward
from .coupled_compiled_baseline import parameters,proposals,trace
from .coupled_reference import solve_reference
from .coupled_grid import operating_cost

def run(root,out,n):
    torch.set_num_threads(1)
    g=hard_grid(case())
    opts=proposals(); pp=parameters(g)
    rows=[]
    for seed,anchor in ((318129,719337),(552379,891101)):
        ck=torch.load(root/f"extreme_priority_{anchor}.pt",weights_only=False)
        (u,c),w,mu,sd=prep(g,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":ck["models"]["service_first"]}))
        av=vec(g).astype(float)
        # Disjoint from training and the guarded benchmark's first 128.
        for x in tuple(twin(seed+102,128+n))[128:]:
            q=Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))
            runs=[trace(g,x,opts,pp) for _ in range(5)]
            # Choose the median attained prefix, rather than a retrospective best.
            reached=[sum(it[0]<=2.0 for it in r)-1 for r in runs]
            k=int(np.median(reached))
            if k<0:
                rows.append(dict(seed=seed,id=x.id,miss=True))
                continue
            rule=runs[-1][k][3][1]
            cap=dict(backup_cap=rule.backup+1e-8,reserve_cap=float(rule.reserve_shortfall.sum())+1.e-7)
            xcost=operating_cost(g,rule)
            a=solve_reference(g,x,time_limit=3.,mip_rel_gap=1e-8,fixed_on=q.on,**cap)
            b=solve_reference(g,x,time_limit=3.,mip_rel_gap=1e-8,**cap)
            def info(r):
                return dict(upper=r.upper,lower=r.lower,status=r.status)
            rows.append(dict(seed=seed,id=x.id,cost=xcost,fixed=info(a),free=info(b)))
            out.write_text(json.dumps(rows,indent=2),encoding="utf-8")
        print(seed,len(rows),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--n",type=int,default=16)
    a=p.parse_args()
    run(a.root,a.out,a.n)


