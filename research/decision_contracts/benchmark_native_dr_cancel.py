"""Cancel unnecessary demand deferrals with a matched reduction in recovery."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_storage_thermal_distill import source
from .benchmark_native_storage_thermal_shared_paths import shared
from .benchmark_native_storage_cancel import cancel, reverse_room, prepare, thermal_room,room_path,send_path
from .benchmark_native_decoder import T,U,TF,DS,DX,DB,DA,DR,SL,WW,SW,WI,SO,O

@njit(cache=True)
def undo(q0,f0,b0,st,par,prices,rr,ix,thermal):
    q,f,blocks=q0.copy(),f0.copy(),b0.copy()
    dt,spill,over=par[0],par[4],par[6]
    gain=0.;moves=0;deferred=0.
    n,H=q[T].shape
    eps=.05
    order=np.argsort(-prices)
    for z in range(n):
        for early in range(H-1):
            # Preserve the activated deferral binary and both neighboring ramps.
            if q[DS,z,early]<.1+eps:continue
            low=.1
            r=st[z,DR]
            if early>0:low=max(low,q[DS,z,early-1]-r)
            low=max(low,q[DS,z,early+1]-r)
            for late in range(early+1,H):
                if q[DS,z,early]-low<eps:break
                if q[DX,z,late]<eps:continue
                for ai in ix[z]:
                    if ai<0 or min(q[DS,z,early]-low,q[DX,z,late])<eps:break
                    sr=rr[ai];j=int(sr[0,0])
                    for wc in (O,WW,SW):
                        if q[wc,j,early]<eps:continue
                        for bi in ix[z]:
                            if bi<0 or min(q[DS,z,early]-low,q[DX,z,late],q[wc,j,early])<eps:break
                            lr=rr[bi];k=int(lr[0,0])
                            for gc in (T,WI,SO):
                                if gc==T and not thermal:continue
                                gen=thermal_room(q,st,k,late) if gc==T else q[gc,k,late]
                                if gen<eps:continue
                                value=(over if wc==O else spill)+(st[k,TF] if gc==T else -spill)
                                cap=min(gen,q[DS,z,early]-low,q[DX,z,late],q[wc,j,early],
                                        room_path(f,sr,early),reverse_room(f,lr,late))
                                for h in range(early,late):
                                    cap=min(cap,q[DB,z,h]/dt)
                                if cap<eps:continue
                                for bb in order:
                                    x=min(cap,blocks[z,early,bb])
                                    per=value+prices[bb]
                                    if x<eps or per<=0:continue
                                    q[wc,j,early]-=x
                                    if wc==WW:q[WI,j,early]+=x
                                    if wc==SW:q[SO,j,early]+=x
                                    q[gc,k,late]-=x
                                    if gc==WI:q[WW,k,late]+=x
                                    if gc==SO:q[SW,k,late]+=x
                                    blocks[z,early,bb]-=x
                                    q[DS,z,early]-=x;q[DX,z,late]-=x
                                    for h in range(early,late):
                                        q[DB,z,h]-=dt*x
                                    send_path(f,sr,early,x)
                                    send_path(f,lr,late,-x)
                                    gain+=dt*per*x; deferred+=dt*x;moves+=1
                                    cap-=x
                                    if cap<eps:break
    return q,f,blocks,gain,moves,deferred

def anchor(net,recipes,rank,ck,row):
    data,c,q=source(net,recipes,rank,ck,row)
    initial=q
    _,(q,_)=shared(c,q)
    rr,ix=prepare(c,4)
    x,f,g,_=cancel(q[2],q[4],c.st,c.costs,rr,ix,False)
    return data,c,(q[0]-g,q[1],x,q[3],f,q[5]),initial,q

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
        data,c,q,initial,thermal_stage=anchor(net,recipes,rank,ck,r)
        model=d.build_uc_model(data)
        rec=dict(r,initial=d.metrics(c,initial,0.),thermal_stage=d.metrics(c,thermal_stage,0.))
        rec["base"]=dict(d.metrics(c,q,0.),reduced_mwh=0.,moves=0,audit=d.audit_physical(data,q,model=model))
        arms=("vre","mixed") if i%2==0 else ("mixed","vre")
        for arm in arms:
            times=[]
            for _ in range(4):
                t=perf_counter()
                rr,ix=prepare(c,4)
                x,f,b,g,k,shift=undo(q[2],q[4],q[3],c.st,c.costs,c.dr_cost,rr,ix,arm=="mixed")
                plan=(q[0]-g,q[1],x,b,f,q[5])
                times.append(perf_counter()-t)
            for channel in (U,SL,DA):
                assert np.array_equal(x[channel],q[2][channel])
            assert np.array_equal(x[DB,:,-1],q[2][DB,:,-1])
            rec[arm]=dict(d.metrics(c,plan,float(np.median(times[1:]))),moves=int(k),reduced_mwh=float(shift),
                          audit=d.audit_physical(data,plan,model=model))
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print(i+1,[(a,rec[a]["moves"],round(rec[a]["eur"]-rec["base"]["eur"])) for a in arms],flush=True)
        rows.append(rec)
    rep={"n":len(rows),"max_audit":max(r[a]["audit"] for r in rows for a in ("base","vre","mixed"))}
    for a,b in (("vre","base"),("mixed","base"),("mixed","vre")):
        ab=rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","reduced_mwh"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            ab[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                       wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
