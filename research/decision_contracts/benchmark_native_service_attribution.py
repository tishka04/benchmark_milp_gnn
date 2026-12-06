"""Decompose the frozen actual-service benchmark against the matched offline 60 s reference."""
import argparse
import json
import logging
from math import fsum,isclose
from pathlib import Path
from statistics import median

import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_bridge_dr as shutdown
from .benchmark_native_dr_service import recover_service
from .benchmark_native_decoder import T,N,as_plan
from .benchmark_native_thermal_floor import floor
from .benchmark_low_transfer import evaluate
from .native_objective_components import objective_components

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","eval","refs","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        sid=r["scenario_id"]
        dst=opt.out/(sid+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=s.plan(net,recipes,rank,ck,r,"mixed")
        q,*_=s.apply(c,q,"cover",128)
        q,*_=shutdown.combined(c,q,64)
        q,*_=recover_service(c,q,8,True)
        m=d.build_uc_model(data)
        audited=evaluate(data,as_plan(q),model=m)
        frozen=json.loads((opt.eval/(sid+".json")).read_bytes())
        assert not audited["infeasibilities"] and frozen["path"]==r["path"]
        assert isclose(audited["objective"],frozen["combo8"]["eur"],rel_tol=1.e-10,abs_tol=1.e-4)
        own=objective_components(m)
        # Read reference only after plan and diagnostic physics are complete.
        thermal=float(q[2][T].sum()*c.costs[0])
        vmin=float(floor(c,q[2]).sum()*c.costs[0])
        ref=json.loads((opt.refs/(sid+".json")).read_bytes())
        assert r["path"]==ref["path"] and ref["scenario_id"]==sid
        delta={k:own[k]-ref["components"][k] for k in own}
        assert isclose(fsum(delta.values()),frozen["combo8"]["eur"]-ref["eur"],
                       rel_tol=1.e-9,abs_tol=1.e-4)
        actual_ref=ref["energy"]["p_thermal"]
        rr=dict(r,terminal=ref["termination"],components=delta,
                thermal_gap=thermal-actual_ref,floor_gap=vmin-actual_ref,
                nuclear_gap=float(q[2][N].sum()*c.costs[0])-ref["energy"]["p_nuclear"],
                ens_gap=frozen["combo8"]["ens"]-ref["ue"],
                net_gap=frozen["combo8"]["eur"]-ref["eur"],
                net_ex_ens_gap=frozen["combo8"]["eur"]-ref["eur"]-delta["ens"],
                reducible_at_current_commitment=thermal-vmin,
                export_gap=frozen["combo8"]["gross_exports"]-ref["gross_exports"],
                import_gap=frozen["combo8"]["gross_imports"]-ref["gross_imports"])
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rr))
        tmp.replace(dst)
        rows.append(rr)
        print(i+1,round(rr["thermal_gap"]),round(rr["floor_gap"]),flush=True)
    keys=rows[0]["components"]
    report=dict(n=len(rows),median_delta={k:median(r["components"][k] for r in rows) for k in keys},
                positive_counts={k:sum(r["components"][k]>1.e-6 for r in rows) for k in keys},
                floor_exceeds_ref=sum(r["floor_gap"]>1.e-6 for r in rows))
    for k in ("thermal_gap","floor_gap","reducible_at_current_commitment","export_gap","import_gap","nuclear_gap","ens_gap","net_gap","net_ex_ens_gap"):
        report[k]=median(r[k] for r in rows)
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
