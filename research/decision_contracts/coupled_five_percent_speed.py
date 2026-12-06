"""CPU speed comparison on the frozen V6 grid/day cohorts."""
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import torch

from .coupled_five_percent_frozen import new_grids,ridges
from .coupled_coverage_benchmark import case,prep,vec,Plan,forward,profiles
from .coupled_reference import solve_reference
from .coupled_grid import validate

def run(root):
    torch.set_num_threads(1)
    g=case(); new=new_grids(g)
    rows=[]
    for i,(seed,model) in enumerate(((7693531,875502),(1629029,457723))):
        ck=torch.load(root/f"five_percent_broader_{model}.pt",weights_only=False)
        for tag,gg,xs in [("normal",g,profiles(seed+100,32,"normal")),
                          ("severe",new[i],tuple(ridges(seed+101,32,False))),
                          ("compound",new[1-i],tuple(ridges(seed+102,32,True)))]:
            (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":ck["models"]["broader"]}))
            av=vec(gg).astype(float)
            def f(x): return Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))
            for x in xs[:2]:
                f(x); solve_reference(gg,x,time_limit=3.,mip_rel_gap=1e-8)
            yy=[]
            for j,x in enumerate(xs):
                a=[];b=[];cert=[]
                for k in range(3):
                    def net():
                        t=perf_counter_ns(); q=f(x); a.append((perf_counter_ns()-t)/1e6)
                        assert validate(gg,x,q)
                    def ref():
                        t=perf_counter_ns(); r=solve_reference(gg,x,time_limit=3.,mip_rel_gap=1e-8); b.append((perf_counter_ns()-t)/1e6)
                        assert r.status==0 and r.plan is not None
                        cert.append(100*(r.upper/r.lower-1))
                    if (j+k)%2: net(); ref()
                    else: ref(); net()
                yy.append([float(np.median(a)),float(np.median(b)),max(cert)])
            y=np.asarray(yy)
            s=dict(seed=seed,regime=tag,n=len(xs),median_net=float(np.median(y[:,0])),
                median_milp=float(np.median(y[:,1])),median_ratio=float(np.median(y[:,1]/y[:,0])),
                milp_range=np.quantile(y[:,1],[.05,.95]).tolist(),median_gap_certificate=float(np.median(y[:,2])))
            print(s,flush=True)
            rows.append(s)
            (root/"five_percent_v6_runtime.json").write_text(json.dumps(rows,indent=2))

if __name__=="__main__":
    run(Path(__file__).parent/"results")

