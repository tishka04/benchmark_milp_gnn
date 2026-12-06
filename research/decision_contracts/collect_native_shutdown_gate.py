"""Outcome labels for early stopping, generated only by solver-free branch replay."""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from .benchmark_native_adaptive_shutdown import checkpoints, identical
from .benchmark_native_cache_reinvest import tail
from .benchmark_native_continue_shutdown import validate
from .benchmark_native_decoder import T,U
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_topology_cache import PathCache, install


def replay(net,recipes,rank,ck,r):
    with install(PathCache()):
        data,c,seed=s.plan(net,recipes,rank,ck,r,"mixed")
        seed,*_=s.apply(c,seed,"cover",128)
        gen=checkpoints(c,seed,(64,96,128,160,192))
        _,p=next(gen)
        base=best=tail(c,p);best_cap=64
        seen={id(p):p}
        first=p
        early=old=None
        features=None
        for n,p in gen:
            if id(p) not in seen:
                seen[id(p)]=p
                z=tail(c,p)
                if z[0]<best[0]-1e-7 and guard(c,base if n<=128 else old,z,True):
                    best=z
                    best_cap=n
            if n==96:
                size=max(1., c.dyn[:,:,0].sum()*c.costs[0])
                on=first[2][U].sum()
                features=[(first[0]-p[0])/size,(base[0]-best[0])/size,
                          (first[2][T].sum()-p[2][T].sum())*c.costs[0]/size,
                          float((on-p[2][U].sum())/max(on,1.)),base[1]/size,
                          float(first is not p)]
                early=best
            if n==128:
                old=best
                old_cap=best_cap
        adaptive=best if old_cap==128 else old
        assert early is not None and guard(c,base,adaptive,True)
        assert adaptive[0] <= early[0]+1e-7
        m=d.build_uc_model(data)
        before=validate(data,c,early,m,0.)
        after=before if identical(early,adaptive) else validate(data,c,adaptive,m,0.)
        return list(map(float,features)),before,after,old_cap


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        x,b,a,cap=replay(net,recipes,rank,ck,r)
        row=dict(r,features=x,stop96=b,adaptive=a,old_cap=cap,benefit=float(b["eur"]-a["eur"]))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,cap,round(row["benefit"]),flush=True)
    (opt.out/"label_rows.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
