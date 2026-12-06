"""Paired day-level service regression counts under the real two-ms deadline."""
from pathlib import Path
import numpy as np
import json

def count(data,arm,deadline=2.):
    paired=[]
    for row in data["days"]:
        baseline=np.asarray(row["values"]["compiled"])[:,1,:]
        pred=np.asarray(row["values"][arm])
        differences=[]
        for r in row["times"]:
            candidates=np.flatnonzero(np.asarray(r["compiled"])<=deadline)
            if r[arm][0]<=deadline and len(candidates):
                differences.append(pred-baseline[candidates[-1]])
        if differences:
            paired.append(np.mean(differences,axis=0))
    p=np.asarray(paired).reshape(-1,3)
    eps=1e-6
    return dict(n=len(p),emergency_worse=int(sum(p[:,2]>eps)),
        reserve_worse=int(sum(p[:,1]>eps)),both_no_worse=int(sum((p[:,1]<=eps)&(p[:,2]<=eps))),
        all_no_worse=int(sum(np.all(p<=eps,axis=1))),
        median=np.median(p,axis=0).tolist() if len(p) else None)

if __name__=="__main__":
    root=Path(__file__).parent/"results"
    results={}
    for path in sorted(root.glob("extreme_*.json")):
        result=json.loads(path.read_text())
        if not isinstance(result,dict) or "test" not in result:
            continue
        results[path.stem]={g:{arm:count(d,arm) for arm in d["comp"]} for g,d in result["test"].items()}
    assert results
    (root/"extreme_day_counts.json").write_text(json.dumps(results,indent=2))
    for key,v in results.items():
        print(key, {arm:(s["emergency_worse"],s["reserve_worse"],s["all_no_worse"],s["n"])
                    for arm,s in v["compound_holdout"].items()})

