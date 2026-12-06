"""Can better allocation recover service at the new energy plans?"""
import json
from pathlib import Path
import numpy as np
import torch

from .coupled_v6_service_learning import roll_grids,lull,case,prep,vec,Plan,forward
from .coupled_nodal_reserve_bound import measure

def run(root):
    torch.set_num_threads(1)
    g=case(); new=roll_grids(g)
    out={}
    for seed in (750229,893761):
        ck=torch.load(root/f"v6_service_coverage_{seed}.pt",weights_only=False)
        for tag,gg,xs in [("severe",new[0],tuple(lull(seed+101,80,False))),
                          ("compound",new[1],tuple(lull(seed+102,80,True)))]:
            p={}
            av=vec(gg).astype(float)
            for name in ("replay","coverage"):
                (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":ck["models"][name]}))
                p[name]=[measure(gg,x,Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))) for x in xs]
            ref=np.array(p["replay"]); prop=np.array(p["coverage"])
            r=dict(replay=ref.mean(0).tolist(),coverage=prop.mean(0).tolist(),floor_vs_replay=float((prop[:,1]-ref[:,0]).mean()),
                   days_oracle_no_worse=int(sum(prop[:,1]<=ref[:,0]+1e-6)))
            print(seed,tag,r,flush=True)
            out[f"{seed}:{tag}"]=r
    (root/"v6_coverage_reserve_floor.json").write_text(json.dumps(out,indent=2))

if __name__=="__main__":
    run(Path(__file__).parent/"results")

