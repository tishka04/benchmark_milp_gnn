"""Aggregate four offline diagnostic checks and reconcile fixed objective terms."""
import argparse
import json
from math import fsum, isclose
from pathlib import Path
from statistics import median


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    opt=p.parse_args()
    roots=[json.loads(path.read_bytes()) for path in opt.folder.glob("*.json")
           if path.name not in {"summary.json","reconciled_components.json"}]
    roots=sorted(roots,key=lambda r:r["rank_1based"])
    rows=[]
    for r in roots:
        base=r["baseline"]
        cols={"rank":r["rank_1based"],"reference_gap_ex_ens":r["reference_gap_ex_ens"]}
        for k in ("fixed_modes_lp","release_thermal_mip","release_all_mip"):
            arm=r[k]
            if "eur" not in arm:
                cols[k]={"status":arm["status"],"lower_bound":arm["lower_bound"]}
                continue
            delta=arm["components_delta"].copy()
            # Exact ENS is fixed at baseline by construction. Constant is
            # model bookkeeping, not a physical objective contribution.
            delta["ens"]=delta["constant"]=0.
            if k=="fixed_modes_lp":
                delta["thermal_startup"]=0.
            assert isclose(fsum(delta.values()),-arm["savings_eur"],abs_tol=1.e-4,rel_tol=1.e-10)
            cols[k]=dict(status=arm["status"],savings=arm["savings_eur"],
                         lower_bound=arm["lower_bound"],components_delta=delta,
                         exports_mwh=arm["exports_mwh"]-base["exports_mwh"],
                         co2_t=arm["co2_t"]-base["co2_t"],thermal_hours=arm["thermal_on_hours"]-base["thermal_on_hours"])
        rows.append(cols)
    report=dict(n=len(rows),rows=rows)
    for k in ("fixed_modes_lp","release_thermal_mip","release_all_mip"):
        arms=[r[k] for r in rows if "savings" in r[k]]
        if arms:
            report[k]={a:median(r[a] for r in arms) for a in ("savings","exports_mwh","co2_t","thermal_hours")}
            report[k]["n"]=len(arms)
            report[k]["components_delta"]={c:median(a["components_delta"][c] for a in arms)
                                           for c in arms[0]["components_delta"]}
    (opt.folder/"reconciled_components.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},indent=2))


if __name__=="__main__":
    main()

