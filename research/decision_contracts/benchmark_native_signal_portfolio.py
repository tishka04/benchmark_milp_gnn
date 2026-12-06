"""Explore small structured changes at the network's output, not further local repair."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_anticipation import signals
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_bridge_dr as shutdown
from .benchmark_native_dr_service import recover_service
from .benchmark_native_storage_thermal_shared_paths import shared
from .benchmark_native_storage_cancel import cancel
from .benchmark_native_dr_cancel import undo
from .benchmark_native_storage_export import shift_export
from .benchmark_native_storage_export_reverse import reverse_export
from .benchmark_native_decoder import T,U,TM,SL,as_plan
from .benchmark_low_transfer import evaluate


VARIANTS=("fossil_margin","flex_conservation","joint")


def posttail(c,q):
    _,(q,_)=shared(c,q)
    rr,ix=s.prepare(c,4)
    x,f,credit,_=cancel(q[2],q[4],c.st,c.costs,rr,ix,False)
    x,f,b,saving,_,_=undo(x,f,q[3],c.st,c.costs,c.dr_cost,rr,ix,True)
    return (q[0]-credit-saving,q[1],x,b,f,q[5])


def final(c,q):
    q,*_=s.apply(c,q,"cover",128)
    q,*_=shutdown.combined(c,q,64)
    q,*_=recover_service(c,q,8,True)
    root=int(c.topology[-1,0])
    rr,ix=s.prepare(c,8)
    x,f,m,g,_=shift_export(q[2],q[4],q[5],c.st,c.costs,rr,ix,root)
    x,f,m,h,_,_=reverse_export(x,f,m,c.st,c.costs,rr,ix,root,False)
    return (q[0]-g-h,q[1],x,q[3],f,m)


def perturb(c,raw,y,arm,programmed):
    q=y.copy()
    if arm in ("fossil_margin","joint"):
        need,_,_=signals(c,raw)
        threshold=c.st[:,TM,None]
        # Fixed ReLU weights [1,0] and [1,-1], then [1,-1], produce min.
        overlap=need-np.maximum(0.,need-threshold) if programmed else np.minimum(need,threshold)
        slack=np.maximum(0.,threshold-overlap)
        q[:,:,0]-=.12*slack/np.maximum(threshold,1.e-6)
        q[:,:,1]-=.10
    if arm in ("flex_conservation","joint"):
        q[:,:,(2,3,6)]*=.65
    return q


def guard(c,z,w,strict):
    if w[0]>z[0]+1.e-7 or w[1]>z[1]+1.e-7:
        return False
    if w[2][T].sum()>z[2][T].sum()+1.e-7 or w[5][0].sum()>z[5][0].sum()+1.e-7:
        return False
    return not strict or np.all(w[2][SL]<=z[2][SL]+1.e-8)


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
        ta=perf_counter()
        data,c,z=s.plan(net,recipes,rank,ck,r,"mixed");z=final(c,z)
        sb=perf_counter()-ta
        ta=perf_counter()
        _,c0,raw,y,tr=d.base(net,r)
        signals_t=perf_counter()-ta
        assert np.array_equal(c.topology,c0.topology)
        builder=d.build_uc_model(data)
        rec=dict(r)
        allcost={}
        for arm in ("baseline",)+VARIANTS:
            start=perf_counter()
            if arm=="baseline":
                w=z; sec=sb
            else:
                yp=perturb(c,raw,y,arm,False)
                yp2=perturb(c,raw,y,arm,True)
                assert np.allclose(yp,yp2,atol=1.e-10,rtol=0.)
                q0=d.dispatch(c,yp)
                w=final(c,posttail(c,d.tail(c,q0,yp,recipes,tr)))
                sec=perf_counter()-start
            audit=evaluate(data,as_plan(w),model=builder)
            assert not audit["infeasibilities"] and np.isclose(audit["objective"],w[0],rtol=1.e-10,atol=1.e-4)
            loss=w[2][SL]-z[2][SL]
            rec[arm]=dict(d.metrics(c,w,sec),worse_node_hours=int((loss>1.e-8).sum()),
                          positive_ens_shift_mwh=float(np.maximum(loss,0.).sum()*c.costs[0]),
                          audit=audit["max_violation"],strict=bool(guard(c,z,w,True)),
                          total=bool(guard(c,z,w,False)),on_hours=float(w[2][U].sum()))
            allcost[arm]=w[0]
        portfolio_time=sb+signals_t+sum(rec[a]["seconds"] for a in VARIANTS)
        for tier in ("strict","total"):
            choice=min((a for a in rec if a in allcost and rec[a][tier]),key=lambda a:(allcost[a],a!="baseline"))
            rec[tier]=dict(rec[choice],seconds=portfolio_time,choice=choice)
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,[(a,round(rec[a]["eur"]-rec["baseline"]["eur"])) for a in ("strict","total")],flush=True)
    rep=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("baseline",)+VARIANTS),
             strict_accept={a:sum(r["strict"]["choice"]==a for r in rows) for a in VARIANTS},
             total_accept={a:sum(r["total"]["choice"]==a for r in rows) for a in VARIANTS})
    for a in VARIANTS+("strict","total"):
        rep[a+"__baseline"]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_exports","gross_imports","cycle_mwh","worse_node_hours","positive_ens_shift_mwh"):
            z=np.array([r[a][k]-r["baseline"][k] for r in rows])
            rep[a+"__baseline"][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                       wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()

