"""Shift otherwise discarded renewable energy to replace later thermal output."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_ramp_bundle import slack
from .benchmark_native_residual_long_surplus import prepare
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_decoder import SL,WW,SW,WI,SO,C,B,Q,BM,P,PD,PQ,PM,BP,BE,BC,BR,PP,PE,PC,PR,T,U,TM,TF


@njit(cache=True)
def thermal_room(q,st,k,t):
    _,down=slack(q,st,k,t)
    room=min(down,q[T,k,t]-q[U,k,t]*st[k,TM])
    if t+1<q.shape[2]:
        up,_=slack(q,st,k,t+1)
        room=min(room,up)
    return max(0.,room)


@njit(cache=True)
def bridge4(q0,f0,st,par,rr,ix,allow,target=None):
    q,f=q0.copy(),f0.copy()
    dt,spill=par[0],par[4]
    gain=0.;moves=0
    for late in range(1,q.shape[2]):
        for k in range(len(st)):
            if thermal_room(q,st,k,late)<.05 or (target is not None and not target[k,late]):continue
            for di in ix[k]:
                if di<0 or thermal_room(q,st,k,late)<.05:break
                dest=rr[di]; z=int(dest[0,0])
                if room_path(f,dest,late)<.05:continue
                for kind in range(2):
                    if kind==0:
                        ch,dis,soc,mode,pi,ei,ci,ri=C,B,Q,BM,BP,BE,BC,BR
                        ec,ed=par[7],par[8]
                    else:
                        ch,dis,soc,mode,pi,ei,ci,ri=P,PD,PQ,PM,PP,PE,PC,PR
                        ec,ed=par[9],par[10]
                    if st[z,pi]<.05 or st[z,ei]<.05:continue
                    if q[ch,z,late]>1.e-9 or (not allow and q[mode,z,late]>.5):continue
                    power,energy,cycle,ret=st[z,pi],st[z,ei],st[z,ci],st[z,ri]
                    for early in range(late-1,-1,-1):
                        end=min(power-q[dis,z,late],thermal_room(q,st,k,late),room_path(f,dest,late))
                        if end<.05:break
                        if q[dis,z,early]>1.e-9 or (not allow and q[mode,z,early]<.5):continue
                        ratio=ec*ed*ret**(late-early)
                        if ratio<=0.:continue
                        cap=min(power-q[ch,z,early],end/ratio)
                        for h in range(early,late):
                            cap=min(cap,(energy-q[soc,z,h])/(dt*ec*ret**(h-early)))
                        if cap<.05:continue
                        for ci0 in ix[z]:
                            if ci0<0 or cap<.05:break
                            sr=rr[ci0];j=int(sr[0,0])
                            for si in (WW,SW):
                                x=min(cap,q[si,j,early],room_path(f,sr,early))
                                unit=ratio*st[k,TF]+spill-cycle*(1+ratio)
                                if x<.05 or unit<=0.:continue
                                q[si,j,early]-=x
                                if si==WW:q[WI,j,early]+=x
                                if si==SW:q[SO,j,early]+=x
                                q[ch,z,early]+=x;q[dis,z,late]+=x*ratio
                                q[mode,z,early]=1.;q[mode,z,late]=0.
                                for h in range(early,late):
                                    q[soc,z,h]+=dt*ec*x*ret**(h-early)
                                q[T,k,late]-=ratio*x
                                send_path(f,sr,early,x);send_path(f,dest,late,x*ratio)
                                gain+=dt*x*unit
                                cap-=x;moves+=1
                                if cap<.05:break
    return q,f,gain,moves



def main():
    a=argparse.ArgumentParser(description=__doc__)
    for n in ("cohort","checkpoint","out"):
        a.add_argument("--"+n,type=Path,required=True)
    opt=a.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    m=d.rank_model()
    m.load_state_dict(ck["weights"])
    m.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,b,z,tr=d.base(net,r)
        ref=d.tail(c,b,z,recipes,tr)
        q=ref
        chosen,_=d.select("batched_learned",c,b,z,tr,m,ck["mu"],ck["sd"],"two")
        for raw,v in chosen:
            candidate=d.tail(c,raw,v,recipes,tr)
            if d.safe(c,ref,candidate) and candidate[0]<q[0]-1.e-7:
                q=candidate
        model=d.build_uc_model(data)
        rec=dict(r)
        rec["base"]=dict(d.metrics(c,q,0.),moves=0,audit=d.audit_physical(data,q,model=model))
        for name in (("locked","switch") if i%2==0 else ("switch","locked")):
            times=[]
            for _ in range(4):
                t=perf_counter()
                rr,ix=prepare(c,4)
                x,f,saved,n=bridge4(q[2],q[4],c.st,c.costs,rr,ix,name=="switch")
                plan=(q[0]-saved,q[1],x,q[3],f,q[5])
                times.append(perf_counter()-t)
            assert np.array_equal(x[SL],q[2][SL]) and np.array_equal(x[U],q[2][U])
            assert np.array_equal(x[Q,:,-1],q[2][Q,:,-1]) and np.array_equal(x[PQ,:,-1],q[2][PQ,:,-1])
            rec[name]=dict(d.metrics(c,plan,float(np.median(times[1:]))),moves=int(n),
                           audit=d.audit_physical(data,plan,model=model))
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print(i+1,[(a,rec[a]["moves"],round(rec[a]["eur"]-rec["base"]["eur"])) for a in ("locked","switch")],flush=True)
        rows.append(rec)
    rep={"n":len(rows),"max_audit":max(r[a]["audit"] for r in rows for a in ("base","locked","switch"))}
    for a,b in (("locked","base"),("switch","base"),("switch","locked")):
        ab=rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            ab[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                       wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
