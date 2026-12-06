"""Preserve the accepted four-link plan, then add a matched-budget bridge extension."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as cover
from .benchmark_native_shutdown_bridge_reach import run
from .benchmark_native_shutdown_bridge_dr import combined
from .benchmark_native_decoder import SL,DB,Q,PQ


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
    names=("stop64","flat128","refresh4","refresh8")
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,q=cover.plan(net,recipes,rank,ck,r,"mixed")
            q,*_=cover.apply(c,q,"cover",128)
            builder=d.build_uc_model(data)
            row=dict(r)
            def solve(arm):
                if arm=="flat128":
                    z,m,_=combined(c,q,128)
                    return z, dict(moves=m)
                y,first=run(c,q,4,64)
                if arm=="stop64":
                    return y,first
                z,last=run(c,y,4 if arm=="refresh4" else 8,64)
                return z, dict(moves=first["moves"]+last["moves"],checks=first["checks"]+last["checks"])
            for name in names:
                z,stats=solve(name)
                assert np.array_equal(z[2][[Q,PQ,DB],:,-1],q[2][[Q,PQ,DB],:,-1])
                assert np.array_equal(z[2][SL],q[2][SL])
                row[name]=dict(d.metrics(c,z,0.),**stats,audit=d.audit_physical(data,z,model=builder))
            timing={k:[] for k in names}
            for j in range(4):
                n=(j+i)%4
                for name in names[n:]+names[:n]:
                    t=perf_counter()
                    solve(name)
                    timing[name].append(perf_counter()-t)
            for name in names:
                row[name]["seconds"]=median(timing[name])
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,row[k]["moves"],round(row[k]["eur"]-row["stop64"]["eur"])) for k in names],flush=True)
    out=dict(n=len(rows),max_audit=max(r[k]["audit"] for r in rows for k in names))
    for a,b in (("flat128","stop64"),("refresh4","flat128"),("refresh8","flat128"),("refresh8","refresh4")):
        m=out[a+"_vs_"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","moves"):
            z=np.array([r[a][k]-r[b][k] for r in rows])
            m[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),total=float(z.sum()),
                      lower=int((z< -1.e-6).sum()),higher=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2),flush=True)


if __name__=="__main__":
    main()
