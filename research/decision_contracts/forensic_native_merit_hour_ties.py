"""Audit numerical ties of arithmetic and programmed hour priorities."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .benchmark_native_merit_stack_hour_physics import get,make,directional,a,build,CAP

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args()
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    run=lambda r:build(net,recipes,rank,ck,r,[],CAP)
    rows=[]
    for it in get(opt.cohort):
        _,c,p=make(run,it)
        x=directional(c,p,False); y=directional(c,p,True)
        def select(w):return set(np.argsort(-w,kind="stable")[:8].tolist())
        row=dict(uuid=it["scenario_id"],max_abs=float(np.max(np.abs(x-y))),raw_equal=select(x)==select(y))
        for places in (7,6,5):
            row[str(places)]=select(np.round(x,places))==select(np.round(y,places))
        rows.append(row)
    result=dict(n=len(rows),max_abs=max(r["max_abs"] for r in rows),
                count={k:sum(r[k] for r in rows) for k in ("raw_equal","7","6","5")})
    opt.out.parent.mkdir(exist_ok=True,parents=True)
    opt.out.write_text(json.dumps(dict(summary=result,rows=rows),indent=2))
    print(result,flush=True)

if __name__=="__main__":
    main()
