"""Cancel earlier discharges with later recharges, preserving terminal inventories."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_storage_thermal_distill import source
from .benchmark_native_storage_thermal_shared_paths import shared
from .benchmark_native_storage_cancel import cancel,reverse_room,prepare,thermal_room,room_path,send_path,WW,SW,WI,SO,C,B,Q,P,PD,PQ,BC,BR,PC,PR,T,U,TF,SL
from .benchmark_native_decoder import BE,PE

@njit(cache=True)
def reverse_cancel(q0,f0,st,par,rr,ix,thermal):
    q,f=q0.copy(),f0.copy()
    dt,spill=par[0],par[4]
    gain=0.;moves=0
    n,H=q[T].shape
    eps=.05
    for z in range(n):
        for kind in range(2):
            if kind==0:
                ch,dis,soc=C,B,Q
                energy,cycle,ret=st[z,BE],st[z,BC],st[z,BR]
                ec,ed=par[7],par[8]
            else:
                ch,dis,soc=P,PD,PQ
                energy,cycle,ret=st[z,PE],st[z,PC],st[z,PR]
                ec,ed=par[9],par[10]
            if ret<=0. or ed<=0.:continue
            for late in range(1,H):
                if q[ch,z,late]<eps:continue
                for early in range(late-1,-1,-1):
                    if q[ch,z,late]<eps:break
                    if q[dis,z,early]<eps:continue
                    ratio=ec*ed/ret**(late-early)
                    if ratio<=0.:continue
                    for ai in ix[z]:
                        if ai<0 or q[ch,z,late]<eps or q[dis,z,early]<eps:break
                        er=rr[ai]; j=int(er[0,0])
                        for gc in (T,WI,SO):
                            if gc==T and not thermal:continue
                            available=thermal_room(q,st,j,late) if gc==T else q[gc,j,late]
                            if available<eps:continue
                            saved=st[j,TF] if gc==T else -spill
                            per=cycle*(1+ratio)+ratio*spill+saved
                            if per<=0:continue
                            avail=min(q[ch,z,late],q[dis,z,early]/ratio,available,reverse_room(f,er,late))
                            for h in range(early,late):
                                avail=min(avail,(energy-q[soc,z,h])*ed/(dt*ratio*ret**(h-early)))
                            if avail<eps:continue
                            for ti in ix[z]:
                                if ti<0 or avail<eps:break
                                lr=rr[ti]; k=int(lr[0,0])
                                for sc in (WW,SW):
                                    amount=min(avail,q[sc,k,early]/ratio,room_path(f,lr,early)/ratio)
                                    if amount<eps:continue
                                    a=amount*ratio
                                    q[gc,j,late]-=amount
                                    if gc==WI:q[WW,j,late]+=amount
                                    if gc==SO:q[SW,j,late]+=amount
                                    q[sc,k,early]-=a
                                    wc=WI if sc==WW else SO
                                    q[wc,k,early]+=a
                                    q[ch,z,late]-=amount
                                    q[dis,z,early]-=a
                                    for h in range(early,late):
                                        q[soc,z,h]+=dt*a/ed*ret**(h-early)
                                    send_path(f,er,late,-amount)
                                    send_path(f,lr,early,a)
                                    avail-=amount; moves+=1;gain+=dt*per*amount
                                    if avail<eps:break
    return q,f,gain,moves

def step(q,c,rr,ix,fn):
    x,f,g,k=fn(q[2],q[4],c.st,c.costs,rr,ix,False)
    return (q[0]-g,q[1],x,q[3],f,q[5]),int(k)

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
    arms=("forward","reverse","staged")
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
        j=i%len(arms)
        for arm in arms[j:]+arms[:j]:
            times=[]
            for _ in range(4):
                t=perf_counter()
                rr,ix=prepare(c,4)
                if arm=="forward":
                    plan,k=step(q,c,rr,ix,cancel)
                elif arm=="reverse":
                    plan,k=step(q,c,rr,ix,reverse_cancel)
                else:
                    seed,k0=step(q,c,rr,ix,cancel)
                    plan,k1=step(seed,c,rr,ix,reverse_cancel)
                    k=k0+k1
                times.append(perf_counter()-t)
            for x in (U,SL,T):
                assert np.array_equal(plan[2][x],q[2][x])
            for x in (Q,PQ):
                assert np.array_equal(plan[2][x,:,-1],q[2][x,:,-1])
            rec[arm]=dict(d.metrics(c,plan,float(np.median(times[1:]))),moves=k,
                          audit=d.audit_physical(data,plan,model=model))
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print(i+1,[(a,rec[a]["moves"],round(rec[a]["eur"]-rec["base"]["eur"])) for a in arms],flush=True)
        rows.append(rec)
    rep={"n":len(rows),"max_audit":max(r[a]["audit"] for r in rows for a in ("base",)+arms)}
    for a,b in (("forward","base"),("reverse","forward"),("staged","forward")):
        ab=rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","cycle_mwh"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            ab[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                       wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
