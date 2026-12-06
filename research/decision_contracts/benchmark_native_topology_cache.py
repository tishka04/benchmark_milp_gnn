"""Test exact reuse of static tree paths across the end-to-end hybrid policy."""
import argparse
from contextlib import contextmanager, nullcontext
import json
import logging
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from .benchmark_native_signal_portfolio import final
from .benchmark_native_decoder import as_plan
from .benchmark_low_transfer import evaluate
from .benchmark_native_residual_long_surplus import prepare


class PathCache:
    def __init__(self):
        self.depths={}
        self.context=None
        self.hits=0
        self.misses=0

    def __call__(self,c,depth):
        # A scenario pack is immutable throughout one full policy evaluation.
        if self.context is None:
            self.context=c
        assert c is self.context
        if depth in self.depths:
            self.hits+=1
        else:
            self.depths[depth]=prepare(c,depth)
            self.misses+=1
        return self.depths[depth]


@contextmanager
def install(cache):
    # This isolated evaluation harness does not modify production or frozen code.
    aliases=[m for name,m in tuple(sys.modules.items())
             if name.startswith(__package__+".") and getattr(m,"prepare",None) is prepare
             and m is not sys.modules[__name__]]
    assert len(aliases)>=2
    for m in aliases:m.prepare=cache
    try:
        yield
    finally:
        for m in aliases:m.prepare=prepare


def execute(net,recipes,rank,ck,r,cached):
    memo=PathCache()
    with install(memo) if cached else nullcontext():
        data,c,q=s.plan(net,recipes,rank,ck,r,"mixed")
        q=final(c,q)
    return data,c,q,memo


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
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
        times=[[],[]]
        outcomes={}
        for rep in range(7):
            for a in ((0,1) if (rep+i)%2==0 else (1,0)):
                t=perf_counter();outcomes[a]=execute(net,recipes,rank,ck,r,bool(a));times[a].append(perf_counter()-t)
            data,c,q,_=outcomes[0]
            cached=outcomes[1]
            assert q[:2]==cached[2][:2]
            assert all(np.array_equal(q[j],cached[2][j]) for j in (2,3,4,5))
        audit=evaluate(data,as_plan(q),model=d.build_uc_model(data))
        assert not audit["infeasibilities"] and np.isclose(audit["objective"],q[0],rtol=1.e-10,atol=1.e-4)
        memo=cached[3]
        rec=dict(r,unchanged=True,metrics=d.metrics(c,q,0.),audit=audit["max_violation"],
                 n_paths_cached=memo.misses,n_paths_reused=memo.hits,
                 normal_s=float(np.median(times[0][1:])),cache_s=float(np.median(times[1][1:])))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,rec["n_paths_reused"],round(1000*(rec["cache_s"]-rec["normal_s"]),2),flush=True)
    zs=np.array([r["cache_s"]-r["normal_s"] for r in rows])
    rep=dict(n=len(rows),same=sum(r["unchanged"] for r in rows),max_audit=max(r["audit"] for r in rows),
             median_normal_ms=float(np.median([r["normal_s"] for r in rows])*1000),
             median_cached_ms=float(np.median([r["cache_s"] for r in rows])*1000),
             median_paired_ms=float(np.median(zs)*1000),p90_paired_ms=float(np.quantile(zs,.90)*1000),
             faster=int((zs<0.).sum()),slower=int((zs>0.).sum()),
             median_reuses=float(np.median([r["n_paths_reused"] for r in rows])))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()

