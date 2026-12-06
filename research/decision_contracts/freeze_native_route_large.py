"""Generate an independent larger native tree cohort, without solver outputs."""
import argparse
import hashlib
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from scripts.generate_eval_families import generate_candidate_pool
from src.generator.generator_v1 import load_space
from src.milp.scenario_loader import load_scenario_data
from .benchmark_native_decoder import pack

SEED=871603
ROOT=Path("research/decision_contracts/results/native_route_large_v1")
MIN_SCORE=.45508
N=24

def main():
    global ROOT, SEED
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT)
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--pool",type=int,default=384)
    args=parser.parse_args()
    ROOT,SEED=args.out,args.seed
    ROOT.mkdir(exist_ok=True,parents=True)
    dest=ROOT/"cohort.json"
    if dest.exists():
        print("Already frozen",len(json.loads(dest.read_bytes())["test"]))
        return
    space_path=Path("config/scenario_space.yaml")
    space=load_space(str(space_path))
    space["global"].update(seed=SEED,horizon_hours=24,dt_minutes=60)
    space["global"].pop("mixed_horizons",None)
    space["structure"].update(regions=[16,18],zones_per_region=[11,12])
    space["budget_guard"].update(max_vars_per_scenario=500000,
        max_cons_per_scenario=600000,max_binary_vars_per_scenario=60000,
        reject_if_est_cpu_hours_gt=24)
    pool=generate_candidate_pool(space,args.pool)
    assert len(pool)==args.pool
    floor=max(MIN_SCORE,float(np.quantile([score for _,score in pool],.90)))
    cand=[]
    for i,(raw,score) in enumerate(pool):
        if score<floor:continue
        sid=str(uuid5(NAMESPACE_URL,f"native-route-large-v1:{SEED}:{i}"))
        raw["id"]=sid
        zones=sum(raw["graph"]["zones_per_region"])
        assert 165<=zones<=220
        cand.append((hashlib.sha256(sid.encode()).hexdigest(),raw,zones,score))
    assert len(cand)>=N,(len(cand),floor)
    rr=[]
    for i,(_,raw,zones,score) in enumerate(sorted(cand)[:N]):
        p=ROOT/f"large_{i:03}.json"
        p.write_text(json.dumps(raw,indent=2),encoding="utf-8")
        d=load_scenario_data(p)
        assert d.scenario_id==raw["id"] and len(d.zones)==zones and len(d.periods)==24
        assert pack(d).topology.shape[0]==zones
        rr.append(dict(scenario_id=d.scenario_id,path=str(p),group="high",zones=zones,score=score))
    report=dict(test=rr,score_floor=floor,seed=SEED,pool=len(pool),
                zone_bounds=[165,220],candidates=len(cand),config_sha256=hashlib.sha256(space_path.read_bytes()).hexdigest(),
                dev=json.loads(Path("research/decision_contracts/results/native_ramp_v1/cohort.json").read_bytes())["test"][:1])
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2),encoding="utf-8");tmp.replace(dest)
    print("New generated cohort frozen",len(rr),"floor",floor,"range",min(r["zones"] for r in rr),max(r["zones"] for r in rr),flush=True)

if __name__=="__main__":
    main()
