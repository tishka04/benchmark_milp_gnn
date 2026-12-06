"""Independent headroom audit: exhaustive menu comparison, not a learned policy."""
import argparse
import json
from pathlib import Path

import numpy as np

from .coupled_mixed_factorial import measurements
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid
from .coupled_reserve_headroom import stress_profiles, transfer_grid


def analyze(g, xs):
    records=[]
    for x in xs:
        _,_,_,_,base,y=measurements(g,x)
        safe=np.where(np.all(y[:,:,1:]<=1e-7,axis=2),y[:,:,0],0.)
        singles=min(0.,float(np.min(safe[:,:2])))
        combo=min(0.,float(np.min(safe[:,2])))
        best=min(singles,combo)
        a=y[:,2]-(y[:,0]+y[:,1])
        strong=(safe[:,2]<-1.)&(y[:,:2,0]>=-1e-7).all(1)
        records.append(dict(id=x.id,base=base.tolist(),single=singles,both=best,
                            combination=combo,strong_interaction=int(strong.sum()),
                            n=len(a),interaction_abs_mean=np.abs(a).mean(0).tolist()))
    matrix=np.array([[r[k] for k in ("single","both","combination")] for r in records])
    return dict(n=len(records),mean=matrix.mean(0).tolist(),
                combo_winning_days=int((matrix[:,1]<matrix[:,0]-1.).sum()),
                combo_advantage_eur_day=float((matrix[:,0]-matrix[:,1]).mean()),
                strict_days=sum(r["strong_interaction"]>0 for r in records),days=records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--days",type=int,default=32)
    a=p.parse_args()
    p3,p5=np.random.SeedSequence(a.seed).spawn(2)
    g3,g5=grid(),transfer_grid(5)
    result=dict(seed=a.seed,three=analyze(g3,scenarios(3,24,a.days,p3,"audit")),
                five=analyze(g5,stress_profiles(g5,a.days,p5)))
    a.out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:({i:j for i,j in v.items() if i!="days"} if k!="seed" else v)
                      for k,v in result.items()}),flush=True)

