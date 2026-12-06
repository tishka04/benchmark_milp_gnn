"""Shift eligible load to make room for otherwise constrained exports."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_bridge_dr as dr
from .benchmark_native_decoder import HQ,SL,T,U,DB

EPS=1.e-9

def export_response(c,q,depth):
    # Reuse the exact DR transaction with a non-service market sink.
    from .benchmark_native_shutdown_bridge_dr import deferral
    rr,ix=s.prepare(c,depth)
    root=int(c.topology[-1,0])
    assert c.topology[-1,1]<0
    x=q[2].copy()
    market=q[5].copy()
    x[SL]=0.
    allowed=market[0]<=1.e-9
    available=np.where(allowed,np.maximum(0.,c.costs[12]-market[1]),0.)
    if np.max(available)<.05 or c.costs[2]>=0.:
        return q,0,0.
    x[SL,root]=available
    price=c.costs.copy()
    price[3]=-c.costs[2]  # Incremental export revenue, not VOLL.
    x,f,block,g,moves=deferral(x,q[4],q[3],c.st,c.dyn,price,c.block,c.dr_cost,rr,ix)
    added=available-x[SL,root]
    assert np.min(added)>-1.e-8 and np.all(added[~allowed]==0.)
    market[1]+=added
    market[2,added>1.e-9]=0.
    x[SL]=q[2][SL]
    assert np.array_equal(x[DB,:,-1],q[2][DB,:,-1])
    return (q[0]-g,q[1],x,block,f,market),int(moves),float(c.costs[0]*np.sum(added))
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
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
        q,*_=dr.combined(c,q,32)
        builder=d.build_uc_model(data)
        rec=dict(r,base=dict(d.metrics(c,q,0.),audit=d.audit_physical(data,q,model=builder)))
        for arm in (("route4","route8") if i%2==0 else ("route8","route4")):
            ts=[]
            for _ in range(4):
                t=perf_counter()
                z,moves,volume=export_response(c,q,4 if arm=="route4" else 8)
                ts.append(perf_counter()-t)
            assert np.array_equal(z[2][[SL,T,U,HQ]],q[2][[SL,T,U,HQ]])
            assert np.array_equal(z[5][0],q[5][0])
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),
                audit=d.audit_physical(data,z,model=builder),moved=volume,moves=moves)
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,[(a,round(rec[a]["moved"]),round(rec[a]["eur"]-rec["base"]["eur"]))
                   for a in ("route4","route8")],flush=True)
    rep=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("base","route4","route8")))
    for a,b in (("route4","base"),("route8","base"),("route8","route4")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_exports"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                                    wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
