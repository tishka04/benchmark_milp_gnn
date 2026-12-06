"""Independent reserve attribution with an identical nodal hourly emergency cap."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from .coupled_coverage_benchmark import case,test_grids,new_weather,prep,vec,Plan,forward
from .coupled_grid import validate
from .coupled_nodal_reserve_bound import measure
from .coupled_reference import solve_reference

def run(root, out, n, seconds):
    torch.set_num_threads(1)
    g0=case()
    records=[]
    for seed in (9970313,11293127):
        ck=torch.load(root/f"coverage_{seed}.pt",weights_only=False)
        keys=np.random.SeedSequence(seed).generate_state(40)
        profiles=list(new_weather(int(keys[34]),120))
        # Fixed indices, independent of method outcomes.
        indices=np.random.default_rng(seed+84).permutation(len(profiles))[:n]
        for tag,g in test_grids(g0).items():
            (u,c),w,mu,sd=prep(g,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":ck["models"]["coverage"]}))
            v=vec(g).astype(float)
            for i in indices:
                x=profiles[i]
                q=Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,v,True))
                assert validate(g,x,q)
                s0,s1,_=map(float,measure(g,x,q))
                args=dict(time_limit=seconds,reserve_first=True,backup_cap=np.maximum(q.backup,0.)+1e-8)
                fixed=solve_reference(g,x,fixed_on=q.on,**args)
                free=solve_reference(g,x,**args)
                def bounds(r,ceiling):
                    upper=min(ceiling,r.upper) if r.upper is not None else ceiling
                    lower=max(0.,r.lower or 0.)
                    assert lower<=upper+1e-5
                    return [min(lower,upper),upper]
                s2=bounds(fixed,s1)
                s3=bounds(free,s2[1])
                assert s3[0]<=s2[1]+1e-5
                s2[0]=max(s3[0],s2[0])
                records.append(dict(seed=seed,grid=tag,i=int(i),s0=s0,s1=s1,s2=s2,s3=s3,
                                    lp_status=fixed.status,milp_status=free.status))
                out.write_text(json.dumps(records,indent=2),encoding="utf-8")
                if len(records)%4==0:
                    print(len(records),tag,s2,s3,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--n",type=int,default=16)
    p.add_argument("--seconds",type=float,default=3.)
    a=p.parse_args()
    run(a.root,a.out,a.n,a.seconds)

