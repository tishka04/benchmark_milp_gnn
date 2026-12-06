"""Matched-budget shutdown admission with increasing reach of residual flexibility."""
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
from . import benchmark_native_shutdown_storage_bridge as fwd
from . import benchmark_native_shutdown_bridge_dr as reference
from .benchmark_native_shutdown_dr_distill import trial
from .benchmark_native_decoder import U,SL,Q,PQ,DB,T


def run(c,q,depth,cap):
    rd=cover.prepare(c,14)
    rb=cover.prepare(c,depth)
    z=q
    checks=moves=0
    for k,a,b in fwd.menu(c,q):
        if checks>=cap:
            break
        if not np.all(z[2][U,k,a:b]>.5):
            continue
        z,g=trial(c,z,(k,a,b),rd,rb)
        checks+=1
        moves+=int(g>0.)
    assert np.array_equal(z[2][[Q,PQ,DB],:,-1],q[2][[Q,PQ,DB],:,-1])
    assert np.array_equal(z[2][SL],q[2][SL])
    assert z[5] is q[5]
    assert z[2][T].sum()<=q[2][T].sum()+1.e-7
    return z, dict(checks=checks,moves=moves)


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
    depths=(4,8,14)
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,q=cover.plan(net,recipes,rank,ck,r,"mixed")
            q,*_=cover.apply(c,q,"cover",128)
            builder=d.build_uc_model(data)
            row=dict(r,cover_only=dict(d.metrics(c,q,0.),audit=d.audit_physical(data,q,model=builder)))
            for depth in depths:
                trial_z,stats=run(c,q,depth,64)
                row[str(depth)]=dict(d.metrics(c,trial_z,0.),**stats,audit=d.audit_physical(data,trial_z,model=builder))
                if depth==4:
                    z,*_=reference.combined(c,q,64)
                    assert all(np.array_equal(a,b) for a,b in zip(z,trial_z))
            timing={k:[] for k in depths}
            for j in range(3):
                n=(j+i)%3
                for depth in depths[n:]+depths[:n]:
                    t=perf_counter()
                    run(c,q,depth,64)
                    timing[depth].append(perf_counter()-t)
            for depth in depths:
                row[str(depth)]["seconds"]=median(timing[depth])
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,row[str(k)]["moves"],round(row[str(k)]["eur"]-row["4"]["eur"])) for k in depths],flush=True)
    out=dict(n=len(rows),max_audit=max(r[k]["audit"] for r in rows for k in ("cover_only","4","8","14")))
    for a,b in (("4","cover_only"),("8","4"),("14","4"),("14","8")):
        m=out[a+"_vs_"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","checks","moves"):
            if b=="cover_only" and k in ("checks","moves","seconds"):
                continue
            z=np.array([r[a][k]-r[b][k] for r in rows])
            m[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),total=float(z.sum()),
                      lower=int((z< -1.e-6).sum()),higher=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2),flush=True)


if __name__=="__main__":
    main()
