"""Advance a committed later storage discharge by replacing it with unused later output."""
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
from .benchmark_native_decoder import SL,T,U,O,WW,SW,WI,SO,C,B,Q,BM,P,PD,PQ,PM,BP,BE,BC,BR,PP,PE,PC,PR,DB,as_plan
from .benchmark_low_transfer import evaluate


@njit(cache=True)
def advance_discharge(q0,f0,m0,st,par,rr,ix,root,programmed):
    q,f,m=q0.copy(),f0.copy(),m0.copy()
    dt,price,spill,over,market_cap=par[0],par[2],par[4],par[6],par[12]
    eps=.05
    H=q.shape[2]
    sold=0.
    gain=0.
    moves=0
    for early in range(H-1):
        if m[0,early]>1.e-9 or market_cap-m[1,early]<eps:
            continue
        for ri in ix[root]:
            if ri<0 or market_cap-m[1,early]<eps:
                break
            dest=rr[ri];z=int(dest[0,0])
            room=room_path(f,dest,early)
            if room<eps:
                continue
            for kind in range(2):
                if kind==0:
                    ch,dis,soc,mode,pi,ei,ci,rt=C,B,Q,BM,BP,BE,BC,BR
                    ec,ed=par[7],par[8]
                else:
                    ch,dis,soc,mode,pi,ei,ci,rt=P,PD,PQ,PM,PP,PE,PC,PR
                    ec,ed=par[9],par[10]
                if st[z,pi]<eps or st[z,ei]<eps or q[ch,z,early]>1.e-9:
                    continue
                power,cycle,ret=st[z,pi],st[z,ci],st[z,rt]
                if min(ec,ed,ret)<=0.:
                    continue
                for late in range(early+1,H):
                    head=min(power-q[dis,z,early],room,market_cap-m[1,early])
                    if head<eps:
                        break
                    if q[dis,z,late]<eps:
                        continue
                    ratio=ret**(late-early)
                    if ratio<1.e-12:
                        continue
                    cap=min(head,q[dis,z,late]/ratio)
                    for h in range(early,late):
                        cap=min(cap,max(0.,q[soc,z,h])*ed/(dt*ret**(h-early)))
                    if cap<eps:
                        continue
                    for ri1 in ix[z]:
                        if ri1<0 or cap<eps:
                            break
                        source=rr[ri1];j=int(source[0,0])
                        available=room_path(f,source,late)
                        for si in (O,WW,SW):
                            x=clipmin(cap,max(0.,min(q[si,j,late],available))/ratio,programmed)
                            saved=-price+ratio*(over if si==O else spill)-cycle*(1.-ratio)
                            if x<eps or saved<=0.:
                                continue
                            replaced=x*ratio
                            q[si,j,late]-=replaced
                            if si==WW:
                                q[WI,j,late]+=replaced
                            if si==SW:
                                q[SO,j,late]+=replaced
                            q[dis,z,late]-=replaced
                            q[dis,z,early]+=x
                            q[mode,z,early]=0.
                            for h in range(early,late):
                                q[soc,z,h]-=dt*x*ret**(h-early)/ed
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
        names=("refill","advance","programmed")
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
                    x,f,m,gg,sold,nr=advance_discharge(x,f,m,c.st,c.costs,rr,ix,root,arm=="programmed")
                    g+=gg
                    n+=nr
                ts.append(perf_counter()-t)
            assert np.array_equal(x[[SL,T,U]],q[2][[SL,T,U]]) and np.array_equal(m[0],q[5][0])
            assert np.array_equal(x[[Q,PQ,DB],:,-1],q[2][[Q,PQ,DB],:,-1])
            z=(q[0]-g,q[1],x,q[3],f,m)
            audit=evaluate(data,as_plan(z),model=builder)
            assert not audit["infeasibilities"] and np.isclose(audit["objective"],z[0],rtol=1.e-10,atol=1.e-5)
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),advance_mwh=sold,moves=n,
                          audit=d.audit_physical(data,z,model=builder))
            arms[arm]=z
        assert all(np.allclose(arms["advance"][j],arms["programmed"][j],rtol=0.,atol=1.e-8) for j in (2,3,4,5))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,round(rec["advance"]["advance_mwh"],2),round(rec["advance"]["eur"]-rec["refill"]["eur"]),flush=True)
    rep=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("base","refill","advance","programmed")))
    for a,b in (("refill","base"),("advance","base"),("advance","refill"),("programmed","advance")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_exports"):
            z=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                  wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()

