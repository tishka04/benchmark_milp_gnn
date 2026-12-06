"""Summarize paired inference metrics across the precommitted domain tests."""
import json
from pathlib import Path
import sys
import numpy as np

def work(paths):
    out={}
    for path in paths:
        x=json.loads(Path(path).read_text(encoding="utf-8"))
        results={}
        for tag,domain in x["test"].items():
            p=np.array([r["values"]["conditioned"] for r in domain["days"]])
            m=np.array([r["values"]["masked"] for r in domain["days"]])
            d=p-m
            rng=np.random.default_rng(x["seed"])
            b=d[rng.integers(len(d),size=(10000,len(d)))].mean(1)
            results[tag]={name:{"mean":v["full_mean"],**v["2.0"]["service"],
                               "completion":v["2.0"]["completion"]}
                          for name,v in domain["comp"].items()}
            results[tag]["conditioned_minus_masked"]={"delta":d.mean(0).tolist(),
                       "ci":np.quantile(b,[.025,.975],axis=0).T.tolist()}
            results[tag]["timing"]=domain["times"]
        out[str(x["seed"])]=results
    return out

if __name__=="__main__":
    print(json.dumps(work(sys.argv[1:]),indent=2))

