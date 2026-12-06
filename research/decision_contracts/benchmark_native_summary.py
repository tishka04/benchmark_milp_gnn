"""Join the final native evaluation with offline MILP runs by scenario UUID."""
import argparse
import json
from pathlib import Path
import numpy as np

def load(p):
    return json.loads(p.read_bytes())

def summarize(evaluation, ref_dir):
    data=load(evaluation)
    refs={r["scenario_id"]:r for r in map(load,ref_dir.glob("*_milp.json"))}
    report={"checkpoint_epoch":data["epoch"],"groups":{}}
    for group in ("low","medium","high"):
        rs=[x for x in data["rows"] if x["group"]==group]
        pairs=[(x,refs[x["scenario_id"]]) for x in rs if
               x["scenario_id"] in refs and "objective" in refs[x["scenario_id"]]]
        med=lambda a:float(np.median(a)) if len(a) else None
        report["groups"][group]=gd={"test_count":len(rs),"milp_count":len(pairs),
                "milp_certified_count":sum(y["termination"]=="optimal" for _,y in pairs),
                "milp_ue_median":med([y["unserved"] for _,y in pairs]),
                "zones_min":min(x["zones"] for x in rs),
                "zones_max":max(x["zones"] for x in rs),
                "native_constraints_checked_per_arm":sum(x["learned"]["constraints"] for x in rs)}
        for arm in ("learned","decoder_only","physics_only"):
            if not all(arm in r for r in rs): continue
            obj=lambda r:r[arm]["eur"]
            ue=lambda r:r[arm]["ue_mwh"]
            frac=lambda num,den:100.*(num-den)/abs(den)
            gap=[frac(obj(x),y["objective"]) for x,y in pairs if abs(y["objective"])>1e-6]
            bound=[frac(obj(x),y["lower_bound"]) for x,y in pairs
                   if y.get("lower_bound") is not None and abs(y["lower_bound"])>1e-6
                   and y["lower_bound"]*y["objective"]>0]
            gd[arm]={"median_gap_to_milp_incumbent_pct":med(gap),
                     "median_gap_to_bound_pct":med(bound),
                     "median_regret_to_incumbent_eur":med([obj(x)-y["objective"] for x,y in pairs]),
                     "max_violation":max(x[arm]["max_violation"] for x in rs),
                     "gap_count":len(gap),"within_5pct_incumbent_count":sum(g<=5 for g in gap),
                     "ue_median_mwh":med([ue(x) for x in rs]),
                     "fully_served":sum(ue(x)<=1e-6 for x in rs),
                     "median_delta_vs_decoder_eur":med([obj(x)-x["decoder_only"]["eur"] for x in rs]),
                     "beats_decoder_count":sum(obj(x)<x["decoder_only"]["eur"]-1e-6 for x in rs)}
        if rs and "physics_only" in rs[0]:
            gd["learned_minus_physics_median_eur"]=med([r["learned"]["eur"]-r["physics_only"]["eur"] for r in rs])
            gd["learned_beats_physics_count"]=sum(r["learned"]["eur"]<r["physics_only"]["eur"]-1e-6 for r in rs)
            gd["learned_improves_cost_without_worse_service_count"]=sum(
                r["learned"]["eur"]<r["physics_only"]["eur"]-1.e-6
                and r["learned"]["ue_mwh"]<=r["physics_only"]["ue_mwh"]+1.e-6 for r in rs)
    report["probe"]=next(r for r in data["rows"] if r["group"]=="low" and r["scenario"]=="scenario_00001.json")
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("evaluation",type=Path)
    p.add_argument("references",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    result=json.dumps(summarize(a.evaluation,a.references),indent=2)
    if a.out is not None: a.out.write_text(result,encoding="utf-8")
    print(result)

