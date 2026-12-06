"""Cancel costly existing storage cycles when later curtailed renewables can substitute."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_storage_thermal_distill import source
from .benchmark_native_storage_thermal_shared_paths import shared
from .benchmark_native_storage_thermal import (
    prepare,thermal_room,room_path,send_path,WW,SW,WI,SO,C,B,Q,P,PD,PQ,BC,BR,PC,PR,T,U,TF,SL,
)

@njit(cache=True)
def reverse_room(f,route,h):
    amount=1.e12
    for i in range(1,len(route)):
        l,sg,cap=route[i]
        if l<0:break
        amount=min(amount,cap+sg*f[int(l),h])
    return max(0.,amount)

@njit(cache=True)
def cancel(q0,f0,st,par,rr,ix,thermal):
    q,f=q0.copy(),f0.copy()
    dt,spill=par[0],par[4]
    gain=0.;moves=0
    n,H=q[T].shape
    eps=.05
    for z in range(n):
        for kind in range(2):
            if kind==0:
                ch,dis,soc=C,B,Q
                cycle,ret=st[z,BC],st[z,BR]
                ec,ed=par[7],par[8]
            else:
                ch,dis,soc=P,PD,PQ
                cycle,ret=st[z,PC],st[z,PR]
                ec,ed=par[9],par[10]
            for late in range(1,H):
                if q[dis,z,late]<eps:continue
                for early in range(late-1,-1,-1):
                    if q[dis,z,late]<eps:break
                    if q[ch,z,early]<eps:continue
                    ratio=ec*ed*ret**(late-early)
                    if ratio<=0.:continue
                    # Early less generation balances reduced storage load;
                    # later more renewable generation replaces reduced discharge.
                    for ai in ix[z]:
                        if ai<0 or q[ch,z,early]<eps or q[dis,z,late]<eps:break
                        er=rr[ai]; j=int(er[0,0])
                        for gc in (T,WI,SO):
                            if gc==T and not thermal:continue
                            available=thermal_room(q,st,j,early) if gc==T else q[gc,j,early]
                            if available<eps:continue
                            saved=st[j,TF] if gc==T else -spill
                            per=cycle*(1+ratio)+ratio*spill+saved
                            if per<=0:continue
                            avail=min(q[ch,z,early],q[dis,z,late]/ratio,available,reverse_room(f,er,early))
                            for h in range(early,late):
                                avail=min(avail,q[soc,z,h]/(dt*ec*ret**(h-early)))
                            if avail<eps:continue
                            for ti in ix[z]:
                                if ti<0 or avail<eps:break
                                lr=rr[ti]; k=int(lr[0,0])
                                for sc in (WW,SW):
                                    amount=min(avail,q[sc,k,late]/ratio,room_path(f,lr,late)/ratio)
                                    if amount<eps:continue
                                    a=amount*ratio
                                    q[gc,j,early]-=amount
                                    if gc==WI:q[WW,j,early]+=amount
                                    if gc==SO:q[SW,j,early]+=amount
                                    q[sc,k,late]-=a
                                    wc=WI if sc==WW else SO
                                    q[wc,k,late]+=a
                                    q[ch,z,early]-=amount
                                    q[dis,z,late]-=a
                                    for h in range(early,late):
                                        q[soc,z,h]-=dt*ec*amount*ret**(h-early)
                                    send_path(f,er,early,-amount)
                                    send_path(f,lr,late,a)
                                    avail-=amount; moves+=1;gain+=dt*per*amount
                                    if avail<eps:break
    return q,f,gain,moves

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        p.add_argument("--"+a,type=Path,required=True)
    opt=p.parse_args()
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
        data,c,q=source(net,recipes,rank,ck,r)
        _,(q,_)=shared(c,q)
        model=d.build_uc_model(data)
        rec=dict(r)
        rec["base"]=dict(d.metrics(c,q,0.),moves=0,audit=d.audit_physical(data,q,model=model))
        arms=("vre","mixed") if i%2==0 else ("mixed","vre")
        for arm in arms:
            times=[]
            for _ in range(4):
                t=perf_counter()
                rr,ix=prepare(c,4)
                x,f,g,k=cancel(q[2],q[4],c.st,c.costs,rr,ix,arm=="mixed")
                plan=(q[0]-g,q[1],x,q[3],f,q[5])
                times.append(perf_counter()-t)
            for channel in (U,SL):
                assert np.array_equal(x[channel],q[2][channel])
            for channel in (Q,PQ):
                assert np.array_equal(x[channel,:,-1],q[2][channel,:,-1])
            rec[arm]=dict(d.metrics(c,plan,float(np.median(times[1:]))),moves=int(k),
                          audit=d.audit_physical(data,plan,model=model))
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print(i+1,[(a,rec[a]["moves"],round(rec[a]["eur"]-rec["base"]["eur"])) for a in arms],flush=True)
        rows.append(rec)
    rep={"n":len(rows),"max_audit":max(r[a]["audit"] for r in rows for a in ("base","vre","mixed"))}
    for a,b in (("vre","base"),("mixed","base"),("mixed","vre")):
        ab=rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","cycle_mwh"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            ab[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                       wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
