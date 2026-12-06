"""Economics plus a paired worst two-hour service comparison."""
from pathlib import Path
import json
import sys
import numpy as np
from .coupled_full_distill import case
from .coupled_domain_condition import profiles, holdouts
from .coupled_nodal_stress import shear, service_tails
from .coupled_compiled_baseline import parameters, proposals, trace


def work(paths):
    rows={}
    opts=proposals()
    g=case(); stress=holdouts(g)["stress_grid_front"][0]
    for f in paths:
        x=json.loads(Path(f).read_text(encoding="utf-8"))
        s=x["seed"]
        keys=np.random.SeedSequence(s).generate_state(40)
        rows[s]={}
        for tag,z in x["test"].items():
            w=tag.split("_")[1]
            gg=stress if tag.startswith("stress") else g
            pp=parameters(gg)
            k=int(keys[{"normal":32,"front":33,"shear":34}[w]])
            xs=tuple(shear(k,x["ntest"])) if w=="shear" else profiles(k,x["ntest"],w)
            qq=[trace(gg,p,opts,pp)[-1][3][1] for p in xs]
            bt=service_tails(qq)
            aa=np.array([r["values"]["nodal"] for r in z["days"]])
            bb=np.array([r["values"]["independent"] for r in z["days"]])
            rng=np.random.default_rng(s)
            d=aa-bb
            boots=d[rng.integers(len(d),size=(10000,len(d)))].mean(1)
            rows[s][tag]={
                "rule":z["compiled_means"][-1][1],
                "paired_nodal_vs_independent":{"delta":d.mean(0).tolist(),
                     "ci95":np.quantile(boots,[.025,.975],axis=0).T.tolist()},
                "timed_service":{k:{t:v[t] for t in (".25","0.25","0.5","2.0","5.0") if t in v}
                                 for k,v in z["comp"].items()},
                "times":z["times"],"tails":{"rule_full":bt,**z["tails"]}}
    return rows

if __name__=="__main__":
    print(json.dumps(work(sys.argv[1:]),indent=2))

