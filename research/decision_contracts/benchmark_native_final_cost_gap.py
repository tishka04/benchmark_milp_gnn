"""Offline cost and fixed-commitment thermal-floor decomposition."""
import argparse,json,logging
from pathlib import Path
from statistics import median
import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_final_latency import plan
from .benchmark_native_decoder import as_plan,T,U,TM,WW,SW
from .benchmark_low_transfer import evaluate
from .native_objective_components import objective_components

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for n in ("cohort","eval","refs","checkpoint","out"):
        a.add_argument("--"+n,type=Path,required=True)
    opt=a.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    frozen={r["scenario_id"]:r for r in json.loads(opt.eval.read_bytes())["rows"]}
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        sid=r["scenario_id"]
        dst=opt.out/(sid+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        model_ref=json.loads((opt.refs/(sid+".json")).read_bytes())
        assert model_ref["path"]==frozen[sid]["path"]==r["path"] and model_ref["scenario_id"]==sid
        assert model_ref["limit"]==60.
        data,c,q=plan(net,recipes,rank,ck,r,"mixed")
        model=d.build_uc_model(data)
        a=evaluate(data,as_plan(q),model=model)
        assert not a["infeasibilities"] and abs(a["objective"]-frozen[sid]["mixed"]["eur"])<1.e-4
        parts=objective_components(model)
        delta={k:parts[k]-model_ref["components"][k] for k in parts}
        assert abs(sum(delta.values())-(a["objective"]-model_ref["eur"]))<1.e-4
        m=q[2][U]*c.st[:,TM,None]
        p=q[2][T]
        dt=data.dt_hours
        above=np.maximum(0.,p-m)
        spill=np.maximum(0.,q[2][WW]+q[2][SW])
        thermal=float(p.sum()*dt)
        floor=float(m.sum()*dt)
        target=model_ref["energy"]["p_thermal"]
        item=dict(scenario_id=sid,parts=delta,thermal_mwh=thermal,floor_mwh=floor,
                  ref_thermal_mwh=target,remaining_above_floor_mwh=thermal-floor,
                  unavoidable_gap_at_fixed_u_mwh=max(0.,floor-target),
                  same_hour_spill_and_above_min_mwh=float(dt*np.minimum(above.sum(0),spill.sum(0)).sum()),
                  median_placeholder=None)
        del item["median_placeholder"]
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(item))
        tmp.replace(dst)
        print(i+1,round(item["thermal_mwh"]-target),round(item["unavoidable_gap_at_fixed_u_mwh"]),flush=True)
        rows.append(item)
    report=dict(n=len(rows),median_thermal_gap=median(r["thermal_mwh"]-r["ref_thermal_mwh"] for r in rows),
                median_unavoidable_gap_at_fixed_u=median(r["unavoidable_gap_at_fixed_u_mwh"] for r in rows),
                fixed_u_floor_above_target_n=sum(r["unavoidable_gap_at_fixed_u_mwh"]>1.e-6 for r in rows),
                medians={k:median(r[k] for r in rows) for k in ("thermal_mwh","floor_mwh","ref_thermal_mwh",
                    "remaining_above_floor_mwh","same_hour_spill_and_above_min_mwh")},
                paired_cost_components={k:median(r["parts"][k] for r in rows) for k in rows[0]["parts"]})
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
