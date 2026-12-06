"""Time the frozen pipeline from native scenario file to plan, with audit separate."""
from time import perf_counter
MODULE_ENTRY=perf_counter()

import argparse,json,logging
from pathlib import Path
import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_dr_cancel import anchor,undo,prepare,source

def plan(net,recipes,rank,ck,r,arm):
    if arm=="initial":
        data,c,q=source(net,recipes,rank,ck,r)
        return data,c,q
    data,c,q,*_=anchor(net,recipes,rank,ck,r)
    rr,ix=prepare(c,4)
    x,f,b,g,_,_=undo(q[2],q[4],q[3],c.st,c.costs,c.dr_cost,rr,ix,True)
    return data,c,(q[0]-g,q[1],x,b,f,q[5])

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for n in ("cohort","eval","checkpoint","out"):
        a.add_argument("--"+n,type=Path,required=True)
    a.add_argument("--cold",choices=("initial","mixed"))
    a.add_argument("--index",type=int,default=0)
    args=a.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(args.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=json.loads(args.cohort.read_bytes())["test"]
    frozen={r["scenario_id"]:r for r in json.loads(args.eval.read_bytes())["rows"]}
    assert len(rows)==len(frozen)
    if args.cold:
        r=rows[args.index]
        sid=r["scenario_id"]
        loaded=perf_counter()
        data,c,q=plan(net,recipes,rank,ck,r,args.cold)
        done=perf_counter()
        audit=d.audit_physical(data,q,model=d.build_uc_model(data))
        verified=perf_counter()
        assert frozen[sid]["path"]==r["path"] and abs(frozen[sid][args.cold]["eur"]-q[0])<1.e-4
        report=dict(scenario_id=sid,arm=args.cold,module_to_loaded_s=loaded-MODULE_ENTRY,
                    loaded_to_plan_s=done-loaded,module_to_plan_s=done-MODULE_ENTRY,
                    independent_audit_s=verified-done,audit=audit)
        (args.out/(f"cold_{args.index}_{args.cold}.json")).write_text(json.dumps(report,indent=2))
        print(report,flush=True)
        return
    results=[]
    for i,r in enumerate(rows):
        sid=r["scenario_id"]
        dst=args.out/(sid+".json")
        if dst.exists():
            results.append(json.loads(dst.read_bytes()))
            continue
        assert frozen[sid]["path"]==r["path"]
        ts={"initial":[],"mixed":[]}
        latest={}
        for rep in range(5):
            order=("initial","mixed") if (i+rep)%2==0 else ("mixed","initial")
            for arm in order:
                t=perf_counter()
                latest[arm]=plan(net,recipes,rank,ck,r,arm)
                ts[arm].append(perf_counter()-t)
        rec=dict(r)
        for arm,(data,c,q) in latest.items():
            assert abs(frozen[sid][arm]["eur"]-q[0])<1.e-4
            t=perf_counter()
            residual=d.audit_physical(data,q,model=d.build_uc_model(data))
            rec[arm]=dict(plan_s=float(np.median(ts[arm][1:])),independent_audit_s=perf_counter()-t,
                          audit=residual,eur=float(q[0]))
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print(i+1,rec["initial"]["plan_s"],rec["mixed"]["plan_s"],flush=True)
        results.append(rec)
    report=dict(n=len(results))
    for k in ("plan_s","independent_audit_s"):
        x=np.array([r["initial"][k] for r in results])
        y=np.array([r["mixed"][k] for r in results])
        report[k]=dict(initial_med=float(np.median(x)),mixed_med=float(np.median(y)),
                       paired_med_delta=float(np.median(y-x)),paired_p90_delta=float(np.quantile(y-x,.9)))
    report["max_residual"]=max(r[a]["audit"] for r in results for a in ("initial","mixed"))
    (args.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
