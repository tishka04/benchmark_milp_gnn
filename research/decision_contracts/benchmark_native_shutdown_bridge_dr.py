"""Use recoverable demand deferral as a final fallback to cover a thermal stop."""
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
from .benchmark_native_shutdown_bridge_reverse import recharge_later, combined as storage_only
from .benchmark_native_decoder import U,SL,O,WW,SW,WI,SO,Q,PQ,DS,DX,DB,DA,DM,DR

@njit(cache=True)
def deferral(q0,f0,b0,st,dyn,par,bc,prices,rr,ix):
    q,f,blocks=q0.copy(),f0.copy(),b0.copy()
    dt,voll,spill,over=par[0],par[3],par[4],par[6]
    active=q[DA].sum(axis=1)
    H=q.shape[2]
    targets=np.argwhere(q[SL] >= .05)
    gain=0.;moves=0
    by_price=np.argsort(prices)
    by_spill=(O,WW,SW) if over>=spill else (WW,SW,O)
    for it in range(len(targets)):
        k,early=targets[it,0],targets[it,1]
        if early==H-1:
            continue
        for ri in ix[k]:
            if ri<0 or q[SL,k,early]<.05:
                break
            dest=rr[ri];z=int(dest[0,0])
            if q[DX,z,early]>1.e-9:
                continue
            if q[DA,z,early]<.5 and active[z]>=st[z,DM]-1.e-9:
                continue
            cap=dyn[z,early,5];ramp=st[z,DR]
            if early>0:
                cap=min(cap,q[DS,z,early-1]+ramp)
            cap=min(cap,q[DS,z,early+1]+ramp)
            left=min(cap-q[DS,z,early],q[SL,k,early],room_path(f,dest,early))
            for late in range(early+1,H):
                threshold=.05 if q[DA,z,early]>.5 else .1
                if left<threshold:
                    break
                if q[DA,z,late]>.5:
                    continue
                recovery=max(0.,dyn[z,late,5]*par[11]-q[DX,z,late])
                if recovery<threshold:
                    continue
                for sid in ix[z]:
                    if sid<0 or min(left,recovery)<.05:
                        break
                    src=rr[sid];j=int(src[0,0])
                    room=room_path(f,src,late)
                    if room<.05:
                        continue
                    for waste in by_spill:
                        if q[waste,j,late]<.05:
                            continue
                        for bb in by_price:
                            threshold=.05 if q[DA,z,early]>.5 else .1
                            x=min(left,recovery,q[waste,j,late],room,
                                  bc[z,early,bb]-blocks[z,early,bb])
                            saved=voll-prices[bb]+(over if waste==O else spill)
                            if x<threshold or saved<=0.:
                                continue
                            if q[DA,z,early]<.5:
                                q[DA,z,early]=1.
                                active[z]+=1.
                            blocks[z,early,bb]+=x
                            q[DS,z,early]+=x
                            q[DX,z,late]+=x
                            q[SL,k,early]=max(0.,q[SL,k,early]-x)
                            q[waste,j,late]-=x
                            if waste==WW:
                                q[WI,j,late]+=x
                            if waste==SW:
                                q[SO,j,late]+=x
                            for h in range(early,late):
                                q[DB,z,h]+=dt*x
                            send_path(f,dest,early,x)
                            send_path(f,src,late,x)
                            gain+=dt*x*saved
                            left-=x;recovery-=x;room-=x;moves+=1
    return q,f,blocks,gain,moves
def combined(c,baseline,cap):
    rd,id0=s.prepare(c,14)
    rb,ib=s.prepare(c,4)
    z=baseline
    moves=0
    reverse=0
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
            if np.max(x[SL])>fwd.EPS:
                continue
            g+=h-c.costs[3]*(need-x[SL].sum())*c.costs[0]
        if g<=fwd.EPS:
            continue
        x[SL]=z[2][SL]
        if not (np.array_equal(x[Q,:,-1],z[2][Q,:,-1]) and
                np.array_equal(x[PQ,:,-1],z[2][PQ,:,-1])):
            raise AssertionError("Terminal SOC changed")
        assert np.array_equal(x[DB,:,-1],z[2][DB,:,-1])
        z=(z[0]-g,z[1],x,blocks,f,z[5])
        reverse+=int(n>0)
        moves+=1
    return z,moves,reverse

def forward(c,q,cap):
    z,m,_=storage_only(c,q,cap)
    return z,m,0

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("cohort","checkpoint","out"):
        parser.add_argument("--"+n,type=Path,required=True)
    parser.add_argument("--cap",type=int,default=32)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(a.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    arms={"storage":forward,"storage_and_dr":combined}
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
        for arm in (("storage","storage_and_dr") if i%2==0 else ("storage_and_dr","storage")):
            ts=[]
            for _ in range(4):
                t=perf_counter()
                z,m,n=arms[arm](c,q,a.cap)
                ts.append(perf_counter()-t)
            assert np.array_equal(q[2][SL],z[2][SL])
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),
                moves=m,deferral=n,audit=d.audit_physical(data,z,model=model))
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        rows.append(rec)
        print(i+1,rec["storage_and_dr"]["deferral"],round(rec["storage_and_dr"]["eur"]-rec["storage"]["eur"]),flush=True)
    report=dict(n=len(rows),cap=a.cap,deferral_cases=sum(r["storage_and_dr"]["deferral"]>0 for r in rows),
                max_audit=max(r[k]["audit"] for r in rows for k in ("base","storage_and_dr","storage")))
    for a0,b in (("storage","base"),("storage_and_dr","base"),("storage_and_dr","storage")):
        report[a0+"__"+b]={}
        for key in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r[a0][key]-r[b][key] for r in rows])
            report[a0+"__"+b][key]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                       wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (a.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
