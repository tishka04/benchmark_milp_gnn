"""Summarize paired day-level results without treating scenarios as repeated seeds."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(paths):
    data=[json.loads(p.read_text(encoding="utf-8-sig")) for p in paths]
    if len(set(d["seed"] for d in data))!=len(data):
        raise ValueError("Duplicate portfolios")
    rng=np.random.default_rng(351)
    keys=("cost","reserve","backup")
    arms=[k for k in data[0]["means"] if k!="anticipatory"]
    def arr(d,arm):
        return np.array([[r[arm][k] for k in keys] for r in d["days"]])
    base=np.concatenate([arr(d,"anticipatory") for d in data])
    output=dict(n=len(base),keys=keys,anticipatory=base.mean(0).tolist(),results={})
    for arm in arms:
        absolute=[arr(d,arm) for d in data]
        delta=[a-arr(d,"anticipatory") for a,d in zip(absolute,data,strict=True)]
        boot=np.concatenate([x[rng.integers(0,len(x),(5000,len(x)))] for x in delta],axis=1).mean(1)
        ds=np.concatenate(delta)
        output["results"][arm]=dict(mean=np.concatenate(absolute).mean(0).tolist(),
            delta=ds.mean(0).tolist(),interval=np.quantile(boot,[.025,.975],axis=0).tolist(),
            cheaper=int(np.sum(ds[:,0]<-1e-8)),
            weak_service=int(np.sum(np.any(ds[:,1:]>1e-7,1))),
            strict_joint=int(np.sum((ds[:,0]<-1e-8)&np.all(ds[:,1:]<=1e-7,1))))
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",type=Path,nargs="+")
    a=p.parse_args()
    print(json.dumps(summarize(a.paths),indent=2))
