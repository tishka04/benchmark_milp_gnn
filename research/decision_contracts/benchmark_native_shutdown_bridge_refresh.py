"""Test refreshing shutdown proposals after earlier accepted transactions."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_storage_bridge as b
from .benchmark_native_shutdown_bridge_distill import apply
from .benchmark_native_decoder import SL,U

def refresh(c,q,cap):
    direct,short=s.prepare(c,14),s.prepare(c,4)
    seen=set()
    z=q
    moves=0
    checks=0
    for goal in (cap//2,cap):
        for edit in b.menu(c,z):
            if checks>=goal:
                break
            if edit in seen:
                continue
            seen.add(edit)
            k,a,end=edit
            if not np.all(z[2][U,k,a:end]>.5):
                continue
            checks+=1
            z,g=apply(c,z,edit,direct,short)
            moves+=int(g>0)
    return z,moves,checks

def static(c,q,cap):
    direct,short=s.prepare(c,14),s.prepare(c,4)
    z=q
    moves=0
    checks=0
    for k,a,end in b.menu(c,q):
        if checks>=cap:
            break
        if not np.all(z[2][U,k,a:end]>.5):
            continue
        checks+=1
        z,g=apply(c,z,(k,a,end),direct,short)
        moves+=int(g>0)
    return z,moves,checks

def original(c,q,cap):
    z,m,_,n=b.optimize(c,q,"bridge",cap)
    return z,m,n

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    parser.add_argument("--cap",type=int,default=32)
    a=parser.parse_args()
    assert a.cap>=2
    a.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(a.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    arms={"original":original,"static":static,"refresh":refresh}
    order=list(arms)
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
        k=i%len(order)
        for arm in order[k:]+order[:k]:
            ts=[]
            for _ in range(4):
                t=perf_counter()
                z,m,n=arms[arm](c,q,a.cap)
                ts.append(perf_counter()-t)
            assert n<=a.cap and np.array_equal(q[2][SL],z[2][SL])
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),moves=m,checks=n,
                          audit=d.audit_physical(data,z,model=model))
        dst_tmp=dst.with_suffix(".tmp")
        dst_tmp.write_text(json.dumps(rec))
        dst_tmp.replace(dst)
        rows.append(rec)
        print(i+1,[(arm,rec[arm]["checks"],round(rec[arm]["eur"]-rec["base"]["eur"]))
                   for arm in order],flush=True)
    report=dict(n=len(rows),cap=a.cap,max_audit=max(r[arm]["audit"] for r in rows for arm in order+["base"]))
    for x,y in (("original","base"),("static","original"),("refresh","static"),("refresh","original")):
        report[x+"__"+y]={}
        for key in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r[x][key]-r[y][key] for r in rows])
            report[x+"__"+y][key]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                       wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    report["median_checks"]={arm:float(np.median([r[arm]["checks"] for r in rows])) for arm in order}
    (a.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
