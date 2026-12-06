"""Independent fixed-bit, drop-one-block cost attribution on development cohorts."""
import argparse,json
from pathlib import Path
import numpy as np
import torch

from .coupled_coverage_benchmark import case,test_grids,prep,vec,Plan,forward,new_weather,profiles
from .coupled_reference import solve_reference
from .coupled_grid import operating_cost

def run(root,out,n):
    torch.set_num_threads(1)
    g=case(); far=test_grids(g)["far"]
    rows=[]
    for seed,anchor in ((86771,318129),(66719,552379)):
        ck=torch.load(root/f"extreme_guard_{anchor}.pt",weights_only=False)
        for tag,gg,xs in [("normal",g,profiles(seed+1,n+32,"normal")[32:]),
                          ("severe",far,list(new_weather(seed+2,n+32))[32:])]:
            (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":ck["models"]["anchor"]}))
            av=vec(gg).astype(float)
            for x in xs:
                q=Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))
                masks={"full":{},"storage":{"fixed_soc":q.soc},
                       "demand":{"fixed_debt":q.debt},"flow":{"fixed_flow":q.flow},
                       "thermal":{"fixed_p":q.p},"renewable":{"fixed_renewable":q.renewable}}
                vals={}
                for name,args in masks.items():
                    a=solve_reference(gg,x,time_limit=3.,mip_rel_gap=1e-8,fixed_on=q.on,**args)
                    assert a.plan is not None, (name,a)
                    vals[name]=a.upper
                rows.append(dict(seed=seed,regime=tag,id=x.id,net=operating_cost(gg,q),**vals))
            out.write_text(json.dumps(rows,indent=2),encoding="utf-8")
            cohort=[b for b in rows if b["seed"]==seed and b["regime"]==tag]
            print(seed,tag, {k:round(float(np.median([b[k]-b["full"] for b in cohort])),2)
                            for k in ("net",*list(masks)[1:])},flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--n",type=int,default=16)
    a=p.parse_args()
    run(a.root,a.out,a.n)

