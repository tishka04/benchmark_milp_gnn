"""Measure 32 old checks against 64 checks with compiled eligibility."""
from time import perf_counter

PROCESS_ENTRY = perf_counter()

import argparse
import json
import logging
from pathlib import Path
import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from .benchmark_native_shutdown_bridge_dr import combined
from .benchmark_native_shutdown_compiled_menu import compiled

ARMS={"existing32":(combined,32),"existing64":(compiled,64)}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","eval","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    parser.add_argument("--cold",choices=tuple(ARMS))
    parser.add_argument("--index",type=int,default=0)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(a.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    cases=json.loads(a.cohort.read_bytes())["test"]

    def trial(row,arm):
        data,c,q=s.plan(net,recipes,rank,ck,row,"mixed")
        z,*_=s.apply(c,q,"cover",128)
        fn,cap=ARMS[arm]
        z,*_=fn(c,z,cap)
        return data,c,z

    def audit(row,arm,data,c,z):
        frozen=json.loads((a.eval/(row["scenario_id"]+".json")).read_bytes())
        assert row["path"]==frozen["path"]
        actual=d.metrics(c,z,0.)
        for k in ("eur","ens","direct_co2_t"):
            assert abs(frozen[arm][k]-actual[k])<1.e-4,(arm,k,actual[k],frozen[arm][k])
        t=perf_counter()
        residual=d.audit_physical(data,z,model=d.build_uc_model(data))
        elapsed=perf_counter()-t
        return float(residual),elapsed

    if a.cold:
        row=cases[a.index]
        t=perf_counter()
        data,c,z=trial(row,a.cold)
        done=perf_counter()
        res,verify=audit(row,a.cold,data,c,z)
        out=dict(scenario_id=row["scenario_id"],arm=a.cold,
                 module_to_plan_s=done-PROCESS_ENTRY,loaded_to_plan_s=done-t,
                 independent_audit_s=verify,audit=res)
        (a.out/(f"cold_{a.index}_{a.cold}.json")).write_text(json.dumps(out,indent=2))
        print(out,flush=True)
        return

    rows=[]
    for i,r in enumerate(cases):
        dst=a.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        times={k:[] for k in ARMS}
        plans={}
        for rep in range(5):
            for k in (("existing32","existing64") if (i+rep)%2==0 else ("existing64","existing32")):
                t=perf_counter()
                plans[k]=trial(r,k)
                times[k].append(perf_counter()-t)
        rec=dict(r)
        for k in ARMS:
            res,verify=audit(r,k,*plans[k])
            rec[k]=dict(seconds=float(np.median(times[k][1:])),independent_audit_s=verify,audit=res)
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        rows.append(rec)
        print(i+1,rec["existing32"]["seconds"],rec["existing64"]["seconds"],flush=True)
    summary=dict(n=len(rows),max_audit=max(r[k]["audit"] for r in rows for k in ARMS))
    for k in ("seconds","independent_audit_s"):
        orig=np.array([r["existing32"][k] for r in rows])
        new=np.array([r["existing64"][k] for r in rows])
        delta=new-orig
        summary[k]=dict(original_med=float(np.median(orig)),static_med=float(np.median(new)),
                        paired_med=float(np.median(delta)),paired_p90=float(np.quantile(delta,.9)),
                        static_p90=float(np.quantile(new,.9)))
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
