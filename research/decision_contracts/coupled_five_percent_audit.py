"""Development audit: paired cost optimality gaps and fixed-bit decomposition."""
import argparse,json
from pathlib import Path
import numpy as np
import torch

from .coupled_extreme_guarded import hard_grid,twin
from .coupled_coverage_benchmark import case,test_grids,prep,vec,Plan,forward,new_weather,profiles
from .coupled_compiled_baseline import parameters,proposals,trace
from .coupled_reference import solve_reference
from .coupled_grid import operating_cost,validate

def data(g,q):
    return [operating_cost(g,q),float(q.reserve_shortfall.sum()),float(q.backup.sum())]

def run(root,out,n):
    torch.set_num_threads(1)
    g=case(); far=test_grids(g)["far"]
    rows=[]
    for seed,anchor in ((86771,318129),(66719,552379)):
        ck=torch.load(root/f"extreme_guard_{anchor}.pt",weights_only=False)
        bunch=[("normal",g,profiles(seed+1,n,"normal")),
               ("severe",far,tuple(new_weather(seed+2,n))),
               ("compound",hard_grid(g),tuple(twin(seed+3,n)))]
        for tag,gg,xs in bunch:
            ff={}
            av=vec(gg).astype(float)
            for name,state in ck["models"].items():
                (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":state}))
                ff[name]=lambda x,u=u,c=c,w=w,mu=mu,sd=sd:Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))
            opts=proposals(); ps=parameters(gg)
            trace(gg,xs[0],opts,ps)
            for x in xs:
                plans={k:f(x) for k,f in ff.items()}
                assert all(validate(gg,x,q) for q in plans.values())
                ans=solve_reference(gg,x,mip_rel_gap=1e-8,time_limit=3.)
                assert ans.plan is not None and ans.upper>0 and ans.lower>0
                t=[trace(gg,x,opts,ps) for _ in range(3)]
                k=int(np.median([sum(z[0]<=2.0 for z in a)-1 for a in t]))
                r=plans.copy()
                if k>=0: r["rule"]=t[-1][k][3][1]
                for name in ("anchor","v5"):
                    q=plans[name]
                    fixed=solve_reference(gg,x,mip_rel_gap=1e-8,time_limit=3.,fixed_on=q.on)
                    assert fixed.plan is not None
                    assert fixed.upper<=operating_cost(gg,q)+1e-4
                    r[name+"_fixed"]=fixed.plan
                rows.append(dict(seed=seed,regime=tag,id=x.id,lb=ans.lower,ub=ans.upper,
                                 milp=data(gg,ans.plan),costs={name:data(gg,q) for name,q in r.items()}))
            out.write_text(json.dumps(rows,indent=2),encoding="utf-8")
            cohort=[b for b in rows if b["seed"]==seed and b["regime"]==tag]
            print(seed,tag, {name:np.round(np.median([[100*(b["costs"][name][0]/b["ub"]-1),
                                                        100*(b["costs"][name][0]/b["lb"]-1)]
                       for b in cohort if name in b["costs"]],axis=0),2).tolist() for name in r},flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--n",type=int,default=32)
    a=p.parse_args()
    run(a.root,a.out,a.n)

