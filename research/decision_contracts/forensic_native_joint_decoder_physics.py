"""Offline representation probe: encode existing audited hybrid plans and decode again.

Guided kernel differs from native decode only in the signed flow request.
The requests here come from a solver-free audited plan, not from inference.
"""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch

from .benchmark_native_decoder import (
    NAMES,as_plan,dispatch,limits,storage, D,S,W,R,I,L,
    TC,TM,TR,TS,TD,TP,TU,TF,TK,NC,NM,NK,BP,BE,BI,BC,BR,BL,BH,
    PP,PE,PI,PC,PR,PL,PH,HC,HE,HI,DM,DR,
    T,U,V,N,SO,SW,WI,WW,DS,DX,DB,DA,SL,C,B,Q,BM,H,HS,HQ,P,PD,PQ,PM,O,
)
from .benchmark_native_feedback_commit import build,a,CAP
from src.operational_exit.physics import PHYSICS,validate_dispatch


from .forensic_native_decoder_roundtrip import eval_plan


from .forensic_native_nodal_roundtrip import automatic_assets
from .forensic_native_decoder_roundtrip import inverse
from .benchmark_native_spill_tree import tree,graph_layer
from .benchmark_native_route_service_tree import route_service


def reconstruct_mode(c,truth,y,arm):
    if arm.startswith("context"):
        decoded=dispatch(c,y)
        x,f,m=decoded[2],decoded[4],decoded[5]
        blocks=decoded[3]
    else:
        x,f,m=automatic_assets(truth[2],c.dyn,c.topology,False)
        blocks=truth[3]
    if arm.endswith("serve"):
        x,f,_,_=route_service(x,f,c.topology,c.costs,True)
    if "recut" in arm:
        graph_layer(x,f,*tree(c.topology),True)
    return truth[0],x[SL].sum()*c.costs[0],x,blocks,f,m


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    rec=json.loads(opt.cohort.read_bytes())["test"]
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,it in enumerate(rec):
        uid=it["scenario_id"]
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            r=dict(file=it["path"],uuid=uid)
            data,c,truth,*_=build(net,recipes,rank,ck,r,[],CAP)
            row={"original":eval_plan(data,c,truth,truth,0.)}
            assert row["original"]["valid"]
            y=inverse(c,truth)
            stats={k:[] for k in ("context_recut","absolute_recut","absolute_recut_serve")}
            outcomes={}
            for rep in range(5):
                axes=tuple(stats)
                axis=(i+rep)%len(axes)
                for label in axes[axis:]+axes[:axis]:
                    t=perf_counter()
                    z=reconstruct_mode(c,truth,y,label)
                    stats[label].append(perf_counter()-t)
                    outcomes[label]=z
            for label in outcomes:row[label]=eval_plan(data,c,outcomes[label],truth,median(stats[label][1:]))
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["ens"]-row["original"]["ens"],1),row[k]["valid"]) for k in ("context_recut","absolute_recut","absolute_recut_serve")],flush=True)
    ans=dict(n=len(rows))
    for k in ("context_recut","absolute_recut","absolute_recut_serve"):
        d=ans[k]=dict(valid=sum(r[k]["valid"] for r in rows),same_cost=sum(abs(r[k]["cost"]-r["original"]["cost"])<.001 for r in rows),
                      same_service=sum(r[k]["worse_ens_cells"]==0 and abs(r[k]["ens"]-r["original"]["ens"])<1.e-6 for r in rows))
        for m in ("cost","ens","direct_co2","time","mismatch","commitments","worse_ens_cells","internal_flow_l1","external_flow_l1"):
            x=np.array([r[k][m]-r["original"][m] for r in rows])
            d[m]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),max=float(np.max(x)))
        d["assets_median_l1"]={m:float(median(r[k]["asset_l1"][m] for r in rows)) for m in rows[0][k]["asset_l1"]}
        d["violations"]=sorted({v for r in rows for v in r[k]["violations"]})
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()