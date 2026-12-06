"""Freeze a reproducible critical holdout and optionally run offline 30s references."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from src.analysis.criticality_index import compute_criticality
from .benchmark_native_service_milp import one

def make(exclude=(), namespace="native-coordinate-v1:", limit=24, size_bounds=(88,164), min_score=None):
    root=Path("outputs/load_shifting_v1")
    known={}; high=[]
    for p in root.glob("*_criticality_scenarios/scenario_*.json"):
        d=json.loads(p.read_bytes()); known[d["id"]]=p
        if p.parent.name.startswith("high"):
            high.append(compute_criticality(d).criticality_index)
    official_floor=float(np.quantile(high,.25))
    options=[]
    for p in root.glob("scenarios_v3/scenario_*.json"):
        raw=json.loads(p.read_bytes()); sid=raw["id"]
        zones=sum(raw["graph"]["zones_per_region"])
        if sid in known or not size_bounds[0]<=zones<=size_bounds[1]: continue
        score=compute_criticality(raw).criticality_index
        # Reserve top-decile unexposed cases within the critical size bracket.
        key=hashlib.sha256((namespace+sid).encode()).hexdigest()
        options.append((key,dict(scenario_id=sid,path=str(p),group="high",zones=zones,score=score)))
    n_band=len(options)
    if not options:
        raise ValueError(f"No native scenarios in size bracket {size_bounds}")
    floor=float(np.quantile([r["score"] for _,r in options],.90))
    if min_score is not None:
        floor=max(floor,min_score)
    options=[(key,r) for key,r in options if r["score"]>=floor]
    rows=[r for _,r in sorted(options) if r["scenario_id"] not in exclude][:limit]
    assert len(rows)==len({r["scenario_id"] for r in rows})
    if limit is not None:
        assert len(rows)==limit
    return dict(test=rows,score_floor=floor,official_q25=official_floor,size_band=n_band,candidates=len(options),excluded_uuids=len(known))

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path,required=True);a.add_argument("--refs",action="store_true");a.add_argument("--jobs",type=int,default=5)
    a.add_argument("--components",action="store_true",help="offline attribution; use a distinct output directory")
    a=a.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    f=a.out/"cohort.json"
    if not f.exists():
        r=make(); f.write_text(json.dumps(r,indent=2),encoding="utf-8")
    else:r=json.loads(f.read_bytes())
    print("holdout",len(r["test"]),r.get("score_floor"),r.get("candidates"),flush=True)
    if a.refs:
        ref=a.out/"refs30";ref.mkdir(exist_ok=True)
        args=[(row,30.,str(ref/(row["scenario_id"]+".json")),a.components) for row in r["test"] if not (ref/(row["scenario_id"]+".json")).exists()]
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            for future in as_completed([pool.submit(one,x) for x in args]):
                t=future.result();print(t["path"],t["termination"],t.get("eur"),flush=True)

if __name__=="__main__":main()




