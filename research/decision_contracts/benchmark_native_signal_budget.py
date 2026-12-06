"""Replace, rather than add, one full candidate evaluation with a global network-output edit."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_signal_portfolio import VARIANTS, final, posttail, perturb, guard
from .benchmark_native_decoder import T,SL,as_plan
from .benchmark_low_transfer import evaluate


def global_preview(c,raw,y,tr,programmed):
    # The flexibility channels are zero on this anchor: do not spend a compute slot on a no-op.
    choice="fossil_margin"
    yy=perturb(c,raw,y,choice,programmed)
    assert not np.array_equal(yy,y)
    return choice,d.dispatch(c,yy),yy


def verify(c,recipes,tr,raw,v):
    return final(c,posttail(c,d.tail(c,raw,v,recipes,tr)))


def execute(c,recipes,tr,raw,y,locals_,arm):
    # All arms get the same unedited fallback and same number of long replays.
    z=verify(c,recipes,tr,raw,y)
    if len(locals_)>=2 and arm!="local":
        choice,x,v=global_preview(c,raw,y,tr,arm=="relu")
        proposals=(("local0",*locals_[0]),(choice,x,v))
    else:
        proposals=tuple((f"local{k}",*q) for k,q in enumerate(locals_))
    best=z
    best_arm="fallback"
    for name,q,v in proposals:
        w=verify(c,recipes,tr,q,v)
        if guard(c,z,w,True) and w[0]<best[0]-1.e-7:
            best=w
            best_arm=name
    return best,best_arm,len(proposals)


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
        start=perf_counter()
        data,c,raw,y,tr=d.base(net,r)
        locals_,screens=d.select("batched_learned",c,raw,y,tr,rank,ck["mu"],ck["sd"],"two")
        setup=perf_counter()-start
        builder=d.build_uc_model(data)
        rec=dict(r,screens=screens,slots=len(locals_))
        plans={}
        names=("local","mixed","relu")
        for arm in (names if i%2==0 else names[::-1]):
            times=[]
            for _ in range(4):
                t=perf_counter();w,picked,n=execute(c,recipes,tr,raw,y,locals_,arm);times.append(perf_counter()-t)
            assert n==len(locals_)
            audit=evaluate(data,as_plan(w),model=builder)
            assert not audit["infeasibilities"] and np.isclose(audit["objective"],w[0],rtol=1.e-10,atol=1.e-4)
            plans[arm]=w
            rec[arm]=dict(d.metrics(c,w,setup+float(np.median(times[1:]))),choice=picked,audit=audit["max_violation"])
        u,v,w=(plans[a] for a in names)
        assert all(np.allclose(v[k],w[k],rtol=0.,atol=1.e-8) for k in (2,3,4,5))
        rec["worse_nodes"]=int((v[2][SL]>u[2][SL]+1.e-8).sum())
        rec["reallocated_ens"]=float(np.maximum(0.,v[2][SL]-u[2][SL]).sum()*c.costs[0])
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,rec["slots"],rec["mixed"]["choice"],round(rec["mixed"]["eur"]-rec["local"]["eur"]),flush=True)
    rep=dict(n=len(rows),same_replay_budget=True,swappable_cases=sum(r["slots"]==2 for r in rows),
             worse_nodes_cases=sum(r["worse_nodes"]>0 for r in rows),
             chosen_global=sum(r["mixed"]["choice"] in VARIANTS for r in rows),
             max_audit=max(r[a]["audit"] for r in rows for a in ("local","mixed","relu")))
    for a,b in (("mixed","local"),("relu","mixed")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports","cycle_mwh"):
            z=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                  wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()

