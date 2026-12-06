"""Summaries of the preregistered reserve decoder and headroom-loss contrasts."""
from pathlib import Path
import json
import sys
import numpy as np


def pair(domain,aa,bb,seed):
    a=np.asarray([r["values"][aa] for r in domain["days"]])
    b=np.asarray([r["values"][bb] for r in domain["days"]])
    x=a-b
    rng=np.random.default_rng(seed)
    boots=x[rng.integers(len(x),size=(10000,len(x)))].mean(1)
    return dict(delta=x.mean(0).tolist(),ci=np.quantile(boots,[.025,.975],axis=0).T.tolist())

def work(paths):
    d={}
    for path in paths:
        z=json.loads(Path(path).read_text(encoding="utf-8"))
        s=z["seed"]
        d[s]={}
        for tag,item in z["test"].items():
            timed={k:{t:v[t] for t in ("0.25","0.5","2.0","5.0") if t in v}
                  for k,v in item["comp"].items()}
            d[s][tag]=dict(timing=item["times"],service=timed,
                           allocation_vs_control=pair(item,"allocation","control",s),
                           headroom_vs_allocation=pair(item,"headroom","allocation",s),
                           headroom_vs_control=pair(item,"headroom","control",s),
                           breakdown=item["decomp"],rule_full=item["compiled_means"][-1][1])
    return d

if __name__=="__main__":
    print(json.dumps(work(sys.argv[1:]),indent=2))

