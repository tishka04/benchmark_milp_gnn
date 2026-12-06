"""Independent and stacked solver-free export moves from one frozen service plan."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_bridge_dr as shutdown
from .benchmark_native_dr_service import recover_service
from .benchmark_native_storage_export import shift_export
from .benchmark_native_storage_export_reverse import reverse_export
from .benchmark_native_storage_cancel_export import cancel_for_export
from .benchmark_native_storage_counterflow import cancel_opposed
from .benchmark_native_hydro_retime_export import retime_hydro
from .benchmark_native_undo_dr_export import undo_export
from .benchmark_native_decoder import SL,T,U,DB,Q,PQ,HQ,as_plan
from .benchmark_low_transfer import evaluate


VARIANTS=("cancel_storage","counterflow","hydro","undo_dr")


def step(q,c,rr,ix,root,kind,programmed):
    cost,ens,x,b,f,m=q
    if kind=="undo_dr":
        x,f,b,m,g,v,n=undo_export(x,f,b,m,c.st,c.costs,c.dr_cost,rr,ix,root,programmed)
    else:
        fun={"cancel_storage":cancel_for_export,"counterflow":cancel_opposed,"hydro":retime_hydro}[kind]
        x,f,m,g,v,n=fun(x,f,m,c.st,c.costs,rr,ix,root,programmed)
    return (cost-g,ens,x,b,f,m),n


def used(q,c,rr,ix,root,kind,programmed):
    selected=VARIANTS if kind=="stack" else (kind,)
    n=0
    for v in selected:
        q,j=step(q,c,rr,ix,root,v,programmed)
        n+=j
    return q,n


def same(q,z):
    return q[0]==z[0] and q[1]==z[1] and all(np.array_equal(q[k],z[k]) for k in (2,3,4,5))


def constraints(q,z):
    assert np.array_equal(z[2][[SL,T,U]],q[2][[SL,T,U]])
    assert np.array_equal(z[2][[DB,Q,PQ,HQ],:,-1],q[2][[DB,Q,PQ,HQ],:,-1])
    assert np.all(z[5][0]<=q[5][0]+1.e-8)
    assert np.all(z[5][1]>=q[5][1]-1.e-8)
    assert z[0]<=q[0]+1.e-7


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
        data,c,q=s.plan(net,recipes,rank,ck,r,"mixed");q,*_=s.apply(c,q,"cover",128)
        q,*_=shutdown.combined(c,q,64)
        q,*_=recover_service(c,q,8,True)
        root=int(c.topology[-1,0])
        assert c.topology[-1,1]<0
        rr,ix=s.prepare(c,8)
        x,f,m,g,_=shift_export(q[2],q[4],q[5],c.st,c.costs,rr,ix,root)
        x,f,m,h,_,_=reverse_export(x,f,m,c.st,c.costs,rr,ix,root,False)
        q=(q[0]-g-h,q[1],x,q[3],f,m)
        builder=d.build_uc_model(data)
        baseaudit=evaluate(data,as_plan(q),model=builder)
        assert not baseaudit["infeasibilities"] and np.isclose(baseaudit["objective"],q[0],rtol=1.e-10,atol=1.e-5)
        rec=dict(r,control=dict(d.metrics(c,q,0.),audit=baseaudit["max_violation"]))
        for kind in (VARIANTS+("stack",) if i%2==0 else ("stack",)+VARIANTS[::-1]):
            results={}
            for programmed in ((False,True) if i%2==0 else (True,False)):
                ts=[]
                for _ in range(5):
                    start=perf_counter(); z,n=used(q,c,rr,ix,root,kind,programmed); ts.append(perf_counter()-start)
                constraints(q,z)
                if n==0:
                    assert same(q,z)
                    audit=baseaudit
                else:
                    audit=evaluate(data,as_plan(z),model=builder)
                    assert not audit["infeasibilities"] and np.isclose(audit["objective"],z[0],rtol=1.e-10,atol=1.e-5)
                results[programmed]=z
                arm=kind+("_relu" if programmed else "")
                rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),moves=n,audit=audit["max_violation"])
            a,b=results[False],results[True]
            assert all(np.allclose(a[j],b[j],rtol=0.,atol=1.e-8) for j in (2,3,4,5))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,[(a,round(rec[a]["eur"]-rec["control"]["eur"])) for a in VARIANTS+("stack",)],flush=True)
    rep=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("control",)+VARIANTS+("stack",)))
    for a in VARIANTS+("stack",):
        for x,y in ((a,"control"),(a+"_relu",a)):
            rep[x+"__"+y]={}
            for k in ("eur","ens","direct_co2_t","seconds","gross_exports","gross_imports","cycle_mwh"):
                z=np.array([r[x][k]-r[y][k] for r in rows])
                rep[x+"__"+y][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                      wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()

