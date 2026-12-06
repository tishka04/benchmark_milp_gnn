"""Reconcile paired cost components on the frozen diagnostic cohort."""
from argparse import ArgumentParser
import json
from math import fsum, isclose
from pathlib import Path
from statistics import median, mean

def report(root):
    diag = root / "attribution"
    aa = json.loads((diag/"plans.json").read_bytes())["rows"]
    old = {x["scenario_id"]: x for x in json.loads((root/"test.json").read_bytes())["rows"]}
    assert len(aa)==len(old)==14
    rows = []
    for x in aa:
        sid=x["scenario_id"]
        oldr=json.loads((root/"refs30"/(sid+".json")).read_bytes())
        ref=json.loads((diag/"refs30"/(sid+".json")).read_bytes())
        plan=x["mixed128"]
        assert x["path"]==ref["path"]==oldr["path"]==old[sid]["path"]
        assert sid==ref["scenario_id"]==oldr["scenario_id"]
        for k in ("eur","ens","direct_co2_t"):
            assert isclose(plan[k],old[sid]["mixed128"][k],rel_tol=1.e-10,abs_tol=1.e-4)
        delta={k:v-ref["components"][k] for k,v in plan["components"].items()}
        assert isclose(fsum(delta.values()),plan["eur"]-ref["eur"],rel_tol=1.e-9,abs_tol=1.e-4)
        rows.append(dict(scenario_id=sid,delta=delta,reference_eur=ref["eur"],
                         previous_reference_eur=oldr["eur"],
                         reference_termination=ref["termination"],
                         total_gap=fsum(delta.values()),non_ens_gap=fsum(delta.values())-delta["ens"]))
    cc={k:dict(median=median([r["delta"][k] for r in rows]),
               mean=mean([r["delta"][k] for r in rows]),
               positive=sum(r["delta"][k]>1.e-4 for r in rows)) for k in rows[0]["delta"]}
    return dict(n=len(rows),median_total=median(r["total_gap"] for r in rows),
                median_non_ens=median(r["non_ens_gap"] for r in rows),
                changed_reference_costs=sum(not isclose(r["reference_eur"],r["previous_reference_eur"],
                    rel_tol=1.e-10,abs_tol=1.e-4) for r in rows),
                components=cc,rows=rows)

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    res=report(a.root)
    (a.root/"attribution"/"attribution_summary.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in res.items() if k!="rows"},indent=2))
