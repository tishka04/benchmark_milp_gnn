"""Ex-post attainable cost with no more total ENS or direct CO2.
Not a predictor or a latency result. Uses only previously audited plans.
"""
import argparse
import json
from pathlib import Path
from statistics import median

ARMS = ("physical", "first_only", "second_only", "both")
TOL = 1e-6

def summarize(rows, baseline):
    savings, co2, ens, ranks = [], [], [], dict.fromkeys(ARMS, 0)
    for row in rows:
        base = row[baseline]
        eligible = [arm for arm in ARMS
                    if row[arm]["ens"] <= base["ens"] + TOL
                    and row[arm]["direct_co2_t"] <= base["direct_co2_t"] + TOL]
        arm = min(eligible, key=lambda a: (row[a]["eur"], a != baseline))
        chosen = row[arm]
        ranks[arm] += 1
        savings.append(base["eur"] - chosen["eur"])
        co2.append(chosen["direct_co2_t"] - base["direct_co2_t"])
        ens.append(chosen["ens"] - base["ens"])
    return dict(n=len(rows), wins=sum(v>TOL for v in savings), median_eur=median(savings),
                sum_eur=sum(savings), median_ens=median(ens), median_direct_co2_t=median(co2),
                choices=ranks)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    opt = parser.parse_args()
    rows = []
    for path in sorted(opt.rows.glob("*.json")):
        row = json.loads(path.read_bytes())
        if not all(a in row for a in ARMS):
            continue
        if not all(row[a].get("audit", 0. if "uuid" in row else float("inf")) < 1e-5 for a in ARMS):
            raise ValueError(f"Unverified audit in {path.name}")
        rows.append(row)
    result = {"all": {a: summarize(rows,a) for a in ("physical","both")}}
    for family in sorted({r["family"] for r in rows if "family" in r}):
        rr = [r for r in rows if r.get("family") == family]
        result[family] = {a: summarize(rr,a) for a in ("physical","both")}
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
