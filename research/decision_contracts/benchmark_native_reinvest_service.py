"""Test one more audited service pass using already cached longer paths."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from .benchmark_native_cache_reinvest import prefixes,tail
from .benchmark_native_dr_service import recover_service
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_topology_cache import PathCache,install
from .benchmark_native_decoder import SL,as_plan
from .benchmark_low_transfer import evaluate


def base_plan(net,recipes,rank,ck,r,memo):
    with install(memo):
        data,c,q=s.plan(net,recipes,rank,ck,r,"mixed")
        q,*_=s.apply(c,q,"cover",128)
        snap,_=prefixes(c,q,(64,96,128))
        base=tail(c,snap[64])
        best=base
        seen={id(snap[64])}
        for cap in (96,128):
            if id(snap[cap]) in seen:
                continue
            seen.add(id(snap[cap]))
            nxt=tail(c,snap[cap])
            if guard(c,base,nxt,True) and nxt[0]<best[0]-1.e-7:
                best=nxt
        return data,c,best


def extend(c,q,depth,memo):
    with install(memo):
        nxt,*_=recover_service(c,q,depth,True)
    return nxt if guard(c,q,nxt,True) and nxt[0]<q[0]-1.e-7 else q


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
        memo=PathCache()
        data,c,q=base_plan(net,recipes,rank,ck,r,memo)
        assert 8 in memo.depths and 14 in memo.depths
        m=d.build_uc_model(data)
        baseaudit=evaluate(data,as_plan(q),model=m)
        assert not baseaudit["infeasibilities"] and np.isclose(baseaudit["objective"],q[0],rtol=1.e-10,atol=1.e-4)
        rec=dict(r,base=dict(d.metrics(c,q,0.),audit=baseaudit["max_violation"]))
        for depth in ((8,14) if i%2==0 else (14,8)):
            times=[]
            for _ in range(5):
                t=perf_counter();w=extend(c,q,depth,memo);times.append(perf_counter()-t)
            a=baseaudit if w is q else evaluate(data,as_plan(w),model=m)
            assert not a["infeasibilities"] and np.isclose(a["objective"],w[0],rtol=1.e-10,atol=1.e-4)
            assert np.all(w[2][SL]<=q[2][SL]+1.e-8)
            rec[f"extra{depth}"]=dict(d.metrics(c,w,float(np.median(times[1:]))),audit=a["max_violation"])
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,[(a,round(rec[a]["ens"]-rec["base"]["ens"],2)) for a in ("extra8","extra14")],flush=True)
    rep=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("base","extra8","extra14")))
    for a,b in (("extra8","base"),("extra14","base"),("extra14","extra8")):
        rep[a+"__"+b]={}
        for k in ("eur","eur_excl_ens","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            z=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                  wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()

