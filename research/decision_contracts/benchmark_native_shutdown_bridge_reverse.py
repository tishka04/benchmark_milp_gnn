"""Use energy already stored to bridge a stop, then recharge from later spill."""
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
from .benchmark_native_shutdown_bridge_refresh import static
from .benchmark_native_decoder import U,SL,O,WW,SW,WI,SO,C,B,Q,BM,P,PD,PQ,PM,BP,BE,BC,BR,PP,PE,PC,PR

@njit(cache=True)
def recharge_later(q0,f0,st,par,rr,ix):
    q,f=q0.copy(),f0.copy()
    dt,voll,spill,over=par[0],par[3],par[4],par[6]
    gain,moves=0.,0
    eps=.05
    H=q.shape[2]
    targets=np.argwhere(q[SL] >= eps)
    for it in range(len(targets)):
        k,early=targets[it,0],targets[it,1]
        if early==H-1:
            continue
        for ri in ix[k]:
            if ri<0 or q[SL,k,early]<eps:
                break
            dest=rr[ri];z=int(dest[0,0])
            room=max(0.,room_path(f,dest,early))
            if room<eps:
                continue
            for kind in range(2):
                if kind==0:
                    ch,dis,soc,mode,pi,ei,ci,ri0=C,B,Q,BM,BP,BE,BC,BR
                    ec,ed=par[7],par[8]
                else:
                    ch,dis,soc,mode,pi,ei,ci,ri0=P,PD,PQ,PM,PP,PE,PC,PR
                    ec,ed=par[9],par[10]
                if st[z,pi]<eps or st[z,ei]<eps or q[ch,z,early]>1.e-9:
                    continue
                power,cycle,ret=st[z,pi],st[z,ci],st[z,ri0]
                if min(ec,ed,ret)<=0.:
                    continue
                for late in range(early+1,H):
                    end=min(power-q[dis,z,early],room,q[SL,k,early])
                    if end<eps:
                        break
                    if q[dis,z,late]>1.e-9:
                        continue
                    ratio=ret**(late-early)/(ec*ed)
                    if ratio<=1.e-12:
                        continue
                    cap=min(end,(power-q[ch,z,late])/ratio)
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
                            x=min(cap,min(q[si,j,late],available)/ratio)
                            saved=voll+ratio*(over if si==O else spill)-cycle*(1.+ratio)
                            if x<eps or saved<=0.:
                                continue
                            charge=x*ratio
                            q[si,j,late]-=charge
                            if si==WW:
                                q[WI,j,late]+=charge
                            if si==SW:
                                q[SO,j,late]+=charge
                            q[ch,z,late]+=charge
                            q[dis,z,early]+=x
                            q[mode,z,late]=1.
                            q[mode,z,early]=0.
                            for h in range(early,late):
                                q[soc,z,h]-=dt*x*ret**(h-early)/ed
                            q[SL,k,early]=max(0.,q[SL,k,early]-x)
                            send_path(f,source,late,charge)
                            send_path(f,dest,early,x)
                            cap-=x
                            room-=x
                            available-=charge
                            gain+=dt*x*saved
                            moves+=1
                            if cap<eps:
                                break
    return q,f,gain,moves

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
        if need>fwd.EPS:
            x,f,h,_=fwd.bridge4(x,f,c.st,c.costs,rb,ib,True,x[SL]>fwd.EPS)
            if np.max(x[SL])>fwd.EPS:
                x,f,j,n=recharge_later(x,f,c.st,c.costs,rb,ib)
                h+=j
            if np.max(x[SL])>fwd.EPS:
                continue
            g+=h-c.costs[3]*(need-x[SL].sum())*c.costs[0]
        if g<=fwd.EPS:
            continue
        x[SL]=z[2][SL]
        if not (np.array_equal(x[Q,:,-1],z[2][Q,:,-1]) and
                np.array_equal(x[PQ,:,-1],z[2][PQ,:,-1])):
            raise AssertionError("Terminal SOC changed")
        z=(z[0]-g,z[1],x,z[3],f,z[5])
        reverse+=int(n>0)
        moves+=1
    return z,moves,reverse

def forward(c,q,cap):
    z,m,_=static(c,q,cap)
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
    arms={"forward":forward,"both":combined}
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
        for arm in (("forward","both") if i%2==0 else ("both","forward")):
            ts=[]
            for _ in range(4):
                t=perf_counter()
                z,m,n=arms[arm](c,q,a.cap)
                ts.append(perf_counter()-t)
            assert np.array_equal(q[2][SL],z[2][SL])
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),
                moves=m,reverse=n,audit=d.audit_physical(data,z,model=model))
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        rows.append(rec)
        print(i+1,rec["both"]["reverse"],round(rec["both"]["eur"]-rec["forward"]["eur"]),flush=True)
    report=dict(n=len(rows),cap=a.cap,reverse_cases=sum(r["both"]["reverse"]>0 for r in rows),
                max_audit=max(r[k]["audit"] for r in rows for k in ("base","both","forward")))
    for a0,b in (("forward","base"),("both","base"),("both","forward")):
        report[a0+"__"+b]={}
        for key in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r[a0][key]-r[b][key] for r in rows])
            report[a0+"__"+b][key]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                       wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (a.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
