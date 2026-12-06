"""Report paired held-out results; days, not initialization reruns, are samples."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np


def summarize(paths):
    data=[json.loads(path.read_text(encoding="utf-8-sig")) for path in paths]
    modes=("merit","masked","mixed")
    if len({d["seed"] for d in data})!=len(data):
        raise ValueError("Duplicate portfolios")
    rng=np.random.default_rng(8149)
    metrics=tuple(data[0]["runs"][0]["merit"]["means"])
    def arr(d,arm,k):
        return np.mean(np.array([[day[k] for day in run[arm]["days"]] for run in d["runs"]]),axis=0)
    cfg=[]
    for d in data:
        if len(d["runs"])!=d["starts"]:
            raise ValueError(f"Unfinished run {d['seed']}")
        cfg.append(dict(seed=d["seed"],days=d["test"],starts=d["starts"],
                        mean={m:float(arr(d,m,"cost").mean()) for m in modes},
                        grouped_selected=sum(r["mixed"]["updates"].get("group",0) for r in d["runs"]),
                        training_steps=d["train"]*d["epochs"]*d["starts"]))
    comparisons=[]
    for left,right in (("masked","merit"),("mixed","merit"),("mixed","masked")):
        diffs=[arr(d,left,"cost")-arr(d,right,"cost") for d in data]
        boot=np.concatenate([x[rng.integers(0,len(x),(5000,len(x)))] for x in diffs],axis=1).mean(1)
        win=sum(r[left]["means"]["cost"]<r[right]["means"]["cost"] for d in data for r in d["runs"])
        comparisons.append(dict(left=left,right=right,
                                daily_difference=float(np.concatenate(diffs).mean()),
                                conditional_95_ci=np.quantile(boot,[.025,.975]).tolist(),
                                wins=int(win),runs=sum(d["starts"] for d in data),
                                day_wins=int(sum(np.sum(x<0) for x in diffs))))
    return dict(days=sum(d["test"] for d in data),portfolios=cfg,
                means={m:{k:float(np.concatenate([arr(d,m,k) for d in data]).mean()) for k in metrics}
                       for m in modes},comparisons=comparisons)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",type=Path,nargs="+")
    a=p.parse_args()
    print(json.dumps(summarize(a.paths),indent=2))
