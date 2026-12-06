"""Minimum emergency supply at the V6 service and five-percent cost caps."""
import json
from pathlib import Path
import numpy as np
import torch

from .coupled_five_percent_frozen import roll_grids,lull
from .coupled_coverage_benchmark import case,prep,vec,Plan,forward
from .coupled_grid import operating_cost
from .coupled_reference import solve_reference

def run(root):
    torch.set_num_threads(1)
    g=case(); new=roll_grids(g)
    rows=[]
    for i,(seed,model) in enumerate(((7738269,127934),(6369133,118837))):
        ck=torch.load(root/f"five_percent_polish_{model}.pt",weights_only=False)
        for tag,gg,xs in [("severe",new[i],tuple(lull(seed+901,24,False))),
                          ("compound",new[1-i],tuple(lull(seed+902,24,True)))]:
            (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":ck["models"]["replay"]}))
            av=vec(gg).astype(float)
            for x in xs:
                q=Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))
                ref=solve_reference(gg,x,time_limit=3.,mip_rel_gap=1e-8)
                assert ref.status==0 and ref.plan is not None
                r=min(ref.plan.reserve_shortfall.sum(),q.reserve_shortfall.sum())+1.e-7
                cap=1.05*ref.lower+1.e-7
                opts=dict(time_limit=3.,mip_rel_gap=1e-8,backup_first=True,reserve_cap=r,cost_cap=cap)
                same=solve_reference(gg,x,fixed_on=q.on,**opts)
                free=solve_reference(gg,x,**opts)
                for answer in (same,free):
                    if answer.plan is not None:
                        assert operating_cost(gg,answer.plan)<=cap+1e-3
                        assert answer.plan.reserve_shortfall.sum()<=r+1e-5
                rows.append(dict(seed=seed,regime=tag,id=x.id,now=float(q.backup.sum()),
                    ref=float(ref.plan.backup.sum()),fixed=same.upper,free=free.upper,
                    fixed_lb=same.lower,free_lb=free.lower,status=[same.status,free.status]))
            rr=[r for r in rows if r["seed"]==seed and r["regime"]==tag]
            means={k:float(np.mean([b[k] for b in rr if b[k] is not None])) for k in ("now","ref","fixed","free")}
            print(seed,tag,means,[sum(b[k] is not None for b in rr) for k in ("fixed","free")],flush=True)
            (root/"v6_service_frontier.json").write_text(json.dumps(rows,indent=2))

if __name__=="__main__":
    run(Path(__file__).parent/"results")

