"""Cancel expensive shifted demand when later recovery would crowd out exports."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_bridge_dr as shutdown
from .benchmark_native_dr_service import recover_service
from .benchmark_native_storage_export import shift_export
from .benchmark_native_storage_export_reverse import reverse_export
from .benchmark_native_commit_route import room_path, send_path
from .benchmark_native_route_service_tree import clipmin
from .benchmark_native_decoder import T,U,SL,O,WW,SW,WI,SO,DS,DX,DB,DA,DR,Q,PQ,as_plan
from .benchmark_low_transfer import evaluate


@njit(cache=True)
def undo_export(q0,f0,b0,m0,st,par,prices,rr,ix,root,programmed):
    q,f,blocks,m=q0.copy(),f0.copy(),b0.copy(),m0.copy()
    dt,price,spill,over,market_cap=par[0],par[2],par[4],par[6],par[12]
    eps=.05
    H=q.shape[2]
    sold=0.
    gain=0.
    moves=0
    by_price=np.argsort(-prices)
    by_spill=(O,WW,SW) if over>=spill else (WW,SW,O)
    for di in ix[root]:
        if di<0:
            break
        dest=rr[di];z=int(dest[0,0])
        for a in range(H-1):
            if q[DS,z,a]<.1+eps:
                continue
            ramp=st[z,DR]
            low=max(.1,q[DS,z,a+1]-ramp)
            if a>0:low=max(low,q[DS,z,a-1]-ramp)
            if q[DS,z,a]-low<eps:
                continue
            for b in range(a+1,H):
                if q[DS,z,a]-low<eps:
                    break
                if m[0,b]>1.e-9 or q[DX,z,b]<eps:
                    continue
                rest=min(q[DS,z,a]-low,q[DX,z,b],market_cap-m[1,b],room_path(f,dest,b))
                for h in range(a,b):rest=min(rest,q[DB,z,h]/dt)
                if rest<eps:
                    continue
                for ri in ix[z]:
                    if ri<0 or rest<eps:
                        break
                    path=rr[ri];j=int(path[0,0])
                    room=room_path(f,path,a)
                    if room<eps:
                        continue
                    for sc in by_spill:
                        for k in by_price:
                            upper=max(0.,min(room,q[sc,j,a],blocks[z,a,k]))
                            x=clipmin(rest,upper,programmed)
                            margin=-price+(over if sc==O else spill)+prices[k]
                            if x<eps or margin<=0.:
                                continue
                            q[sc,j,a]-=x
                            if sc==WW:q[WI,j,a]+=x
                            if sc==SW:q[SO,j,a]+=x
                            q[DS,z,a]-=x
                            q[DX,z,b]-=x
                            blocks[z,a,k]-=x
                            for h in range(a,b):q[DB,z,h]-=dt*x
                            m[1,b]+=x
                            m[2,b]=0.
                            send_path(f,path,a,x)
                            send_path(f,dest,b,x)
                            rest-=x;room-=x
                            gain+=dt*margin*x
                            sold+=dt*x
                            moves+=1
    return q,f,blocks,m,gain,sold,moves


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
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
        rec=dict(r,control=d.metrics(c,q,0.))
        plans={}
        for arm in (("normal","programmed") if i%2==0 else ("programmed","normal")):
            ts=[]
            for _ in range(5):
                t=perf_counter()
                x,f,b,m,g,v,n=undo_export(q[2],q[4],q[3],q[5],c.st,c.costs,c.dr_cost,
                                           rr,ix,root,arm=="programmed")
                ts.append(perf_counter()-t)
            assert np.array_equal(x[[SL,T,U,DA]],q[2][[SL,T,U,DA]])
            assert np.array_equal(x[[DB,Q,PQ],:,-1],q[2][[DB,Q,PQ],:,-1])
            assert np.array_equal(m[0],q[5][0])
            z=(q[0]-g,q[1],x,b,f,m)
            audit=evaluate(data,as_plan(z),model=builder)
            assert not audit["infeasibilities"] and np.isclose(audit["objective"],z[0],rtol=1.e-10,atol=1.e-5)
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),exported=v,moves=n,audit=audit["max_violation"])
            plans[arm]=z
        assert all(np.allclose(plans["normal"][j],plans["programmed"][j],rtol=0.,atol=1.e-8)
                   for j in (2,3,4,5))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,round(rec["normal"]["exported"],2),round(rec["normal"]["eur"]-rec["control"]["eur"]),flush=True)
    rep=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("normal","programmed")))
    for a,b in (("normal","control"),("programmed","normal")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_exports"):
            z=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                  wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()

