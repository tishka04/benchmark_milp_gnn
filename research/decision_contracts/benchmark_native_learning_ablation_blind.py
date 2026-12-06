"""Repeat the fixed two-ranker ablation on independently generated extreme trees."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_market_root_preview import plan
from .benchmark_native_learning_ablation import ARMS,ranked

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cohort","checkpoint","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    arms=tuple(ARMS)
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            seconds={m:[] for m in arms}
            for rep in range(3):
                order=arms[(i+rep)%4:]+arms[:(i+rep)%4]
                row=dict(r)
                for m in order:
                    t=perf_counter()
                    with ranked(m):
                        data,c,q=plan(net,recipes,rank,ck,r,"control")
                    if rep==0 and m==order[0]:
                        model=b.d.build_uc_model(data)
                        t=perf_counter() # discarded startup measurement
                    stats=b.validate(data,c,q,model,0.)
                    seconds[m].append(perf_counter()-t)
                    row[m]=stats
            for m in arms:row[m]["seconds"]=median(seconds[m][1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(m,round(row[m]["eur"]-row["physical"]["eur"])) for m in arms],flush=True)
    summary=dict(n=len(rows),max_audit=max(r[m]["audit"] for r in rows for m in arms))
    for m,m0 in (("both","physical"),("first_only","physical"),("second_only","physical"),("second_only","both")):
        w=summary[m+"__"+m0]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r[m][k]-r[m0][k] for r in rows])
            w[k]=dict(med=float(np.median(z)),total=float(z.sum()),p90=float(np.quantile(z,.9)),
                      lower=int((z< -1.e-6).sum()),higher=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
