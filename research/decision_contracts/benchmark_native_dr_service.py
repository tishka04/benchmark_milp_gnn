"""Cover service shortfall by fully recovered demand deferral."""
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
from .benchmark_native_decoder import HQ,SL,T,U,DB,Q,PQ

EPS=1.e-9

def recover_service(c,q,depth,storage=False):
    from .benchmark_native_shutdown_bridge_dr import deferral,recharge_later
    from .benchmark_native_shutdown_storage_bridge import bridge4
    rr,ix=s.prepare(c,depth)
    x,f=q[2],q[4]
    saved=0.;moves=0
    if storage:
        x,f,g,n=bridge4(x,f,c.st,c.costs,rr,ix,True)
        saved+=g;moves+=n
        x,f,g,n=recharge_later(x,f,c.st,c.costs,rr,ix)
        saved+=g;moves+=n
    x,f,block,g,n=deferral(x,f,q[3],c.st,c.dyn,c.costs,c.block,c.dr_cost,rr,ix)
    saved+=g;moves+=n
    assert np.all(x[SL]<=q[2][SL]+1.e-9)
    assert np.array_equal(x[[DB,Q,PQ],:,-1],q[2][[DB,Q,PQ],:,-1])
    ens=float(c.costs[0]*x[SL].sum())
    return (q[0]-saved,ens,x,block,f,q[5]),moves,q[1]-ens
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
        q,*_=dr.combined(c,q,64)
        builder=d.build_uc_model(data)
        rec=dict(r,base=dict(d.metrics(c,q,0.),audit=d.audit_physical(data,q,model=builder)))
        for arm in (("route4","route8","combo8") if i%2==0 else ("combo8","route8","route4")):
            ts=[]
            for _ in range(4):
                t=perf_counter()
                z,moves,volume=recover_service(c,q,4 if arm=="route4" else 8,arm=="combo8")
                ts.append(perf_counter()-t)
            assert np.array_equal(z[2][[T,U,HQ]],q[2][[T,U,HQ]])
            assert np.array_equal(z[5][0],q[5][0])
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),
                audit=d.audit_physical(data,z,model=builder),moved=volume,moves=moves)
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,[(a,round(rec[a]["moved"]),round(rec[a]["eur"]-rec["base"]["eur"]))
                   for a in ("route4","route8","combo8")],flush=True)
    rep=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("base","route4","route8","combo8")))
    for a,b in (("route4","base"),("route8","base"),("route8","route4"),("combo8","base"),("combo8","route8")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_exports"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                                    wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
