"""Try an equal-budget 16-check continuation after preserving the strong 64+64 plan."""
import argparse
import logging
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
from .benchmark_native_shutdown_online_backup import run,d,cover,bridge,SL,Q,PQ,DB

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,q=cover.plan(net,recipes,rank,ck,r,"mixed")
            q,*_=cover.apply(c,q,"cover",128)
            q,_=bridge(c,q,4,64)
            q,_=bridge(c,q,8,64)
            model=d.build_uc_model(data)
            row=dict(r,baseline=dict(d.metrics(c,q,0.),audit=d.audit_physical(data,q,model=model)))
            ts={name:[] for name in ("control","reallocation")}
            for j in range(4):
                order=("control","reallocation") if (j+i)%2==0 else ("reallocation","control")
                for arm in order:
                    t=perf_counter()
                    z,stats=run(c,q,arm=="reallocation",16)
                    ts[arm].append(perf_counter()-t)
                    if j==0:
                        assert np.array_equal(z[2][SL],q[2][SL])
                        assert np.array_equal(z[2][[Q,PQ,DB],:,-1],q[2][[Q,PQ,DB],:,-1])
                        row[arm]=dict(d.metrics(c,z,0.),**stats,audit=d.audit_physical(data,z,model=model))
            for arm in ts:
                row[arm]["seconds"]=median(ts[arm][1:])
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1,row["reallocation"]["reallocations"],round(row["reallocation"]["eur"]-row["control"]["eur"]),flush=True)
    rep=dict(n=len(rows),reallocating_cases=sum(row["reallocation"]["reallocations"]>0 for row in rows),
             max_audit=max(row[k]["audit"] for row in rows for k in ("control","reallocation")))
    for k in ("eur","ens","direct_co2_t","seconds","checks","moves"):
        z=np.array([row["reallocation"][k]-row["control"][k] for row in rows])
        rep[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.9)),total=float(z.sum()),
                    lower=int((z< -1.e-6).sum()),higher=int((z>1.e-6).sum()))
    for arm in ("control","reallocation"):
        rep[arm+"_vs_preserved_base"]={}
        for k in ("eur","ens","direct_co2_t"):
            z=np.array([row[arm][k]-row["baseline"][k] for row in rows])
            rep[arm+"_vs_preserved_base"][k]=dict(med=float(np.median(z)),total=float(z.sum()),lower=int(sum(z< -1.e-6)),higher=int(sum(z>1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()
