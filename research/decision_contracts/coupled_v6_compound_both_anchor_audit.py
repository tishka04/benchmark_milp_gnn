"""Offline audit: can fixed commitments beat the best component of both anchors?"""
import json
from pathlib import Path
import numpy as np
import torch

from .coupled_v6_compound_local import case, roll_grids, lull
from .coupled_coverage_benchmark import prep, vec, Plan, forward
from .coupled_grid import operating_cost, validate
from .coupled_reference import solve_reference


def run(root):
    g=case(); grids=roll_grids(g)
    result={}
    for i,seed in enumerate((465908,975861)):
        gg=grids[i]
        stem=root/f"v6_compound_local_{seed}"
        ck=torch.load(stem.with_suffix(".pt"),weights_only=False)
        pilot=json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))["test"]["compound"]["days"]
        rows=[]
        xs=tuple(lull(seed+19813,len(pilot),True))
        state=ck["models"]["floor"]
        (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":state}))
        av=vec(gg).astype(float)
        for k in range(0,len(xs),2):
            x=xs[k]; r=pilot[k]
            assert x.id==r["id"]
            q=Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))
            lim=np.minimum(r["values"]["floor"],r["values"]["replay"])
            cfg=dict(time_limit=3.,mip_rel_gap=1e-8,backup_first=True,
                     cost_cap=float(lim[0])+1e-6,reserve_cap=float(lim[1])+1e-7)
            opt=solve_reference(gg,x,fixed_on=q.on,**cfg)
            if opt.plan is not None:
                assert validate(gg,x,opt.plan)
                assert operating_cost(gg,opt.plan)<=lim[0]+1e-3
                assert opt.plan.reserve_shortfall.sum()<=lim[1]+1e-5
            rows.append(dict(id=x.id,target=lim.tolist(),backup_opt=opt.upper,lower=opt.lower,status=opt.status))
        good=[r["target"][2]-r["backup_opt"] for r in rows if r["backup_opt"] is not None and r["status"]==0]
        result[seed]=dict(n=len(rows),certified=len(good),strictly_beats=sum(h>.02 for h in good),
                          mean_gain=float(np.mean(good)) if good else None,
                          worst_gain=min(good,default=None),rows=rows)
        output=dict(result[seed]);output.pop("rows")
        print(seed,output,flush=True)
    (root/"v6_compound_both_anchor_audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__=="__main__":
    torch.set_num_threads(1)
    run(Path(__file__).parent/"results")

