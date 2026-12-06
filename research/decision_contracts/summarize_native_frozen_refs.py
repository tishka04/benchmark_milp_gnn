"""Pair frozen decision metrics to the offline HiGHS certificates, by UUID."""
import argparse
import json
from pathlib import Path
from statistics import median


def summarize(eval_path, reference_dir, arms):
    rows = json.loads(eval_path.read_bytes())["rows"]
    assert len(rows) == len({x["scenario_id"] for x in rows})
    pairs = []
    for row in rows:
        path = reference_dir / (row["scenario_id"] + ".json")
        if not path.exists():
            continue
        ref = json.loads(path.read_bytes())
        assert row["scenario_id"] == ref["scenario_id"] and row["path"] == ref["path"]
        if ref["lower_bound"] is not None and "eur" in ref:
            assert ref["lower_bound"] <= ref["eur"] + 1.e-4
        pairs.append((row, ref))
    ma = lambda vals: median(vals) if vals else None
    report = {"n": len(rows), "references":len(pairs),
              "incumbents":sum("eur" in r for _,r in pairs),
              "optimal":sum(r["termination"]=="optimal" for _,r in pairs), "arms":{}}
    for arm in arms:
        absolute, absolute_cap, relative, caps, service, carbon = [], [], [], [], [], []
        for x,r in pairs:
            c, lo = x[arm]["eur"], r["lower_bound"]
            if lo is not None:
                assert lo <= c+1.e-4
                absolute_cap.append(max(0.,c-lo))
            if "eur" not in r:
                continue
            u=min(r["eur"],c)
            absolute.append(c-r["eur"])
            service.append(x[arm]["ens"]-r["ue"])
            carbon.append(x[arm]["direct_co2_t"]-r["direct_co2_t"])
            if abs(r["eur"])>1.e-6:
                relative.append(100*(c-r["eur"])/abs(r["eur"]))
            if lo is not None and min(abs(lo),abs(u))>1.e-6 and lo*u>0:
                caps.append(max(100*(c-z)/abs(z) for z in (lo,u)))
        report["arms"][arm] = {
            "paired_median_eur_vs_incumbent":ma(absolute),
            "paired_median_percent_vs_incumbent":ma(relative),
            "median_absolute_regret_upper_bound_eur":ma(absolute_cap),
            "certified_relative_n":len(caps), "certified_within_five":sum(x<=5 for x in caps),
            "paired_median_ens_mwh_vs_incumbent":ma(service),
            "paired_median_direct_co2_t_vs_incumbent":ma(carbon),
        }
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval",type=Path,required=True)
    p.add_argument("--ref-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("arms",nargs="+")
    a=p.parse_args()
    t=json.dumps(summarize(a.eval,a.ref_dir,a.arms),indent=2)
    a.out.write_text(t,encoding="utf-8")
    print(t)
