"""Freeze 24 unused top-decile 64--87-zone cases for the route comparison."""
import hashlib
import json
from pathlib import Path
from .benchmark_native_coordinate_cohort import make

def main():
    root=Path("research/decision_contracts/results")
    out=root/"native_commit_route_v1"/"cohort.json"
    out.parent.mkdir(exist_ok=True,parents=True)
    p=Path(__file__).with_name("benchmark_native_commit_route.py")
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    if out.exists():
        d=json.loads(out.read_bytes())
        assert d["frozen_module_sha256"]==digest
    else:
        used={x["scenario_id"] for f in root.glob("native_*/cohort.json")
              for v in ("test","dev") for x in json.loads(f.read_bytes()).get(v,[])
              if "scenario_id" in x}
        d=make(exclude=used,namespace="native-commit-route-small-v1:",limit=24,size_bounds=(64,87),min_score=0.45508)
        d.update(dev=json.loads((root/"native_ramp_v1/cohort.json").read_bytes())["test"][:1],
                 zone_bounds=[64,87],frozen_module_sha256=digest)
        tmp=out.with_suffix(".tmp")
        tmp.write_text(json.dumps(d,indent=2),encoding="utf-8")
        tmp.replace(out)
    print("frozen",len(d["test"]),d["score_floor"],d["candidates"],flush=True)

if __name__=="__main__":
    main()
