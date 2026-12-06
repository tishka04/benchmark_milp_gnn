"""Test ramp-safe nuclear backup late in an otherwise unchanged thermal-stop verifier."""
from time import perf_counter
import argparse
import json
import logging
from pathlib import Path

import numpy as np
from numba import njit
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_storage_bridge as fwd
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_shutdown_bridge_reverse import recharge_later
from .benchmark_native_decoder import U,SL,Q,PQ,DB,as_plan
from .benchmark_native_dr_service import recover_service
from .benchmark_native_shutdown_bridge_dr import deferral,combined as control
from .benchmark_native_service_nuclear import route_nuclear
from .benchmark_low_transfer import evaluate

def combined(c,baseline,cap,programmed=False):
    rd,id0=s.prepare(c,14)
    rb,ib=s.prepare(c,4)
    z=baseline
    moves=0
    nuclear=0.
    checks=0
    for k,a,b in fwd.menu(c,baseline):
        if checks>=cap:
            break
        if not np.all(z[2][U,k,a:b]>.5):
            continue
        checks+=1
        ok,x,f,g,need=fwd.direct_prefix(z[2],z[4],c.st,c.costs,rd,id0,k,a,b)
        if not ok:
            continue
        n=0
        blocks=z[3]
        if need>fwd.EPS:
            x,f,h,_=fwd.bridge4(x,f,c.st,c.costs,rb,ib,True,x[SL]>fwd.EPS)
            if np.max(x[SL])>fwd.EPS:
                x,f,j,n=recharge_later(x,f,c.st,c.costs,rb,ib)
                h+=j
            if np.max(x[SL])>fwd.EPS:
                x,f,blocks,j,n=deferral(x,f,blocks,c.st,c.dyn,c.costs,c.block,c.dr_cost,rb,ib)
                h+=j
            else:
                n=0
            volume=0.
            if np.max(x[SL])>fwd.EPS:
                x,f,j,volume=route_nuclear(x,f,c.topology,c.st,c.costs,programmed)
                h+=j
            if np.max(x[SL])>fwd.EPS:
                continue
            g+=h-c.costs[3]*(need-x[SL].sum())*c.costs[0]
        else:
            volume=0.
        if g<=fwd.EPS:
            continue
        x[SL]=z[2][SL]
        if not (np.array_equal(x[Q,:,-1],z[2][Q,:,-1]) and
                np.array_equal(x[PQ,:,-1],z[2][PQ,:,-1])):
            raise AssertionError("Terminal SOC changed")
        assert np.array_equal(x[DB,:,-1],z[2][DB,:,-1])
        z=(z[0]-g,z[1],x,blocks,f,z[5])
        nuclear+=volume
        moves+=1
    return z,moves,nuclear

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("cohort","checkpoint","out"):
        parser.add_argument("--"+n,type=Path,required=True)
    parser.add_argument("--cap",type=int,default=64)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(a.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    arms={"control":control,"nuclear":combined,
          "programmed":lambda c,q,cap:combined(c,q,cap,True)}
    rows=[]
    for i,r in enumerate(json.loads(a.cohort.read_bytes())["test"]):
        dst=a.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=s.plan(net,recipes,rank,ck,r,"mixed")
        q,*_=s.apply(c,q,"cover",128)
        model=d.build_uc_model(data)
        rec=dict(r)
        rec["base"]=dict(d.metrics(c,q,0.),audit=d.audit_physical(data,q,model=model))
        results={}
        for arm in (("control","nuclear","programmed") if i%2==0 else ("programmed","nuclear","control")):
            ts=[]
            for _ in range(4):
                t=perf_counter()
                z,m,n=arms[arm](c,q,a.cap)
                assert np.array_equal(q[2][SL],z[2][SL])
                z,*_=recover_service(c,z,8,True)
                ts.append(perf_counter()-t)
            assert np.all(z[2][SL]<=q[2][SL]+1.e-8)
            results[arm]=z
            audit=evaluate(data,as_plan(z),model=model)
            assert not audit["infeasibilities"] and np.isclose(audit["objective"],z[0],rtol=1.e-10,atol=1.e-5)
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),
                moves=m,backup_mwh=float(n if arm!="control" else 0),audit=d.audit_physical(data,z,model=model))
        for j in (2,3,4,5):
            assert np.allclose(results["nuclear"][j],results["programmed"][j],rtol=0.,atol=1.e-8)
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        rows.append(rec)
        print(i+1,round(rec["nuclear"]["backup_mwh"],2),round(rec["nuclear"]["eur"]-rec["control"]["eur"]),flush=True)
    report=dict(n=len(rows),cap=a.cap,nuclear_cases=sum(r["nuclear"]["backup_mwh"]>1.e-8 for r in rows),
                max_audit=max(r[k]["audit"] for r in rows for k in ("base","control","nuclear","programmed")))
    for a0,b in (("nuclear","control"),("programmed","nuclear")):
        report[a0+"__"+b]={}
        for key in ("eur","eur_excl_ens","ens","direct_co2_t","seconds"):
            z=np.array([r[a0][key]-r[b][key] for r in rows])
            report[a0+"__"+b][key]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                       wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (a.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
