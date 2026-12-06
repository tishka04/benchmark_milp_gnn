"""Offline attribution for the frozen two-check learned policy; no solver calls."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_decoder import as_plan
from .benchmark_native_highs_forensics import trace
from .benchmark_low_transfer import evaluate

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("eval","refs","checkpoint","out"):
        p.add_argument("--"+a,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    d.torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=d.torch.load(opt.checkpoint,weights_only=True)
    m=d.rank_model()
    m.load_state_dict(ck["weights"])
    m.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.eval.read_bytes())["rows"]):
        sid=r["scenario_id"]
        dst=opt.out/(sid+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        oracle=json.loads((opt.refs/(sid+".json")).read_bytes())
        assert oracle["scenario_id"]==sid and oracle["path"]==r["path"]
        data,c,b,z,tr=d.base(net,r)
        ref=d.tail(c,b,z,recipes,tr)
        q=ref
        chosen,_=d.select("batched_learned",c,b,z,tr,m,ck["mu"],ck["sd"],"two")
        for raw,v in chosen:
            candidate=d.tail(c,raw,v,recipes,tr)
            if d.safe(c,ref,candidate) and candidate[0]<q[0]-1.e-7:
                q=candidate
        assert abs(r["learned"]["eur"]-q[0])<1.e-4
        model=d.build_uc_model(data)
        audit=evaluate(data,as_plan(q),model=model)
        assert not audit["infeasibilities"] and abs(audit["objective"]-q[0])<1.e-4
        ours=trace(model)
        parts={k:ours["components"][k]-oracle["components"][k] for k in ours["components"]}
        assert abs(sum(parts.values())-(q[0]-oracle["eur"]))<1.e-4
        rec={"scenario_id":sid,"parts":parts,"dt_hours":data.dt_hours,"ours":ours,
             "gap":q[0]-oracle["eur"],"excl_ens_gap":q[0]-oracle["eur"]-parts["ens"],
             "direct_co2_gap":r["learned"]["direct_co2_t"]-oracle["direct_co2_t"]}
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print(i+1,sid,flush=True)
        rows.append(rec)
    rep={"n":len(rows),"paired_median_gap":median(r["gap"] for r in rows),
         "paired_median_excl_ens_gap":median(r["excl_ens_gap"] for r in rows),
         "paired_median_direct_co2_gap":median(r["direct_co2_gap"] for r in rows),
         "component_medians":{k:median(r["parts"][k] for r in rows) for k in rows[0]["parts"]}}
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
