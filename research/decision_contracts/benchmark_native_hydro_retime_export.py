"""Advance hydropower for export while replacing its late output by otherwise unused energy."""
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
from .benchmark_native_decoder import SL,T,U,O,WW,SW,WI,SO,C,B,Q,BM,P,PD,PQ,PM,BP,BE,BC,BR,PP,PE,PC,PR,DB,H,HQ,HC,HE,as_plan
from .benchmark_low_transfer import evaluate


@njit(cache=True)
def retime_hydro(q0,f0,m0,st,par,rr,ix,root,programmed):
    q,f,m=q0.copy(),f0.copy(),m0.copy()
    dt,price,spill,over,market_cap=par[0],par[2],par[4],par[6],par[12]
    eps=.05
    nt=q.shape[2]
    sold=0.
    gain=0.
    moves=0
    for early in range(nt-1):
        if m[0,early]>1.e-9 or market_cap-m[1,early]<eps:
            continue
        for ri in ix[root]:
            if ri<0 or market_cap-m[1,early]<eps:
                break
            dest=rr[ri];z=int(dest[0,0])
            room=room_path(f,dest,early)
            if room<eps:
                continue
            if st[z,HE]<=eps or st[z,HC]<=eps:
                continue
            for late in range(early+1,nt):
                head=min(st[z,HC]-q[H,z,early],room,market_cap-m[1,early])
                if head<eps:
                    break
                if q[H,z,late]<eps:
                    continue
                ratio=1.
                if ratio<1.e-12:
                    continue
                cap=min(head,q[H,z,late]/ratio)
                for h in range(early,late):
                    cap=min(cap,max(0.,q[HQ,z,h])/dt)
                if cap<eps:
                    continue
                for ri1 in ix[z]:
                    if ri1<0 or cap<eps:
                        break
                    source=rr[ri1];j=int(source[0,0])
                    available=room_path(f,source,late)
                    for si in (O,WW,SW):
                        x=clipmin(cap,max(0.,min(q[si,j,late],available))/ratio,programmed)
                        saved=-price+ratio*(over if si==O else spill)
                        if x<eps or saved<=0.:
                            continue
                        replaced=x*ratio
                        q[si,j,late]-=replaced
                        if si==WW:
                            q[WI,j,late]+=replaced
                        if si==SW:
                            q[SO,j,late]+=replaced
                        q[H,z,late]-=replaced
                        q[H,z,early]+=x
                        for h in range(early,late):
                            q[HQ,z,h]-=dt*x
                        m[1,early]+=x
                        m[2,early]=0.
                        send_path(f,source,late,replaced)
                        send_path(f,dest,early,x)
                        cap-=x
                        room-=x
                        available-=replaced
                        gain+=dt*x*saved
                        sold+=dt*x
                        moves+=1
                        if cap<eps:
                            break
    return q,f,m,gain,sold,moves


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
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=s.plan(net,recipes,rank,ck,r,"mixed");q,*_=s.apply(c,q,"cover",128)
        q,*_=shutdown.combined(c,q,64)
        q,*_=recover_service(c,q,8,True)
        builder=d.build_uc_model(data)
        root=int(c.topology[-1,0])
        assert c.topology[-1,1]<0
        rr,ix=s.prepare(c,8)
        rec=dict(r,base=dict(d.metrics(c,q,0.),audit=d.audit_physical(data,q,model=builder)))
        arms={}
        names=("refill","hydro","programmed")
        for arm in (names if i%2==0 else names[::-1]):
            ts=[]
            for _ in range(4):
                t=perf_counter()
                x,f,m,g,n=shift_export(q[2],q[4],q[5],c.st,c.costs,rr,ix,root)
                x,f,m,gg,_,nr=reverse_export(x,f,m,c.st,c.costs,rr,ix,root,False)
                g+=gg
                n+=nr
                sold=0.
                if arm!="refill":
                    x,f,m,gg,sold,nr=retime_hydro(x,f,m,c.st,c.costs,rr,ix,root,arm=="programmed")
                    g+=gg
                    n+=nr
                ts.append(perf_counter()-t)
            assert np.array_equal(x[[SL,T,U]],q[2][[SL,T,U]]) and np.array_equal(m[0],q[5][0])
            assert np.array_equal(x[[Q,PQ,DB,HQ],:,-1],q[2][[Q,PQ,DB,HQ],:,-1])
            z=(q[0]-g,q[1],x,q[3],f,m)
            audit=evaluate(data,as_plan(z),model=builder)
            assert not audit["infeasibilities"] and np.isclose(audit["objective"],z[0],rtol=1.e-10,atol=1.e-5)
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),hydro_mwh=sold,moves=n,
                          audit=d.audit_physical(data,z,model=builder))
            arms[arm]=z
        assert all(np.allclose(arms["hydro"][j],arms["programmed"][j],rtol=0.,atol=1.e-8) for j in (2,3,4,5))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,round(rec["hydro"]["hydro_mwh"],2),round(rec["hydro"]["eur"]-rec["refill"]["eur"]),flush=True)
    rep=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("base","refill","hydro","programmed")))
    for a,b in (("refill","base"),("hydro","base"),("hydro","refill"),("programmed","hydro")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_exports"):
            z=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                  wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()

