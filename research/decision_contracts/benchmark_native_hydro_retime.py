"""Re-time already scheduled hydro generation to displace thermal.

Replace hydro's former power output with stranded electricity. Preserve
each reservoir's terminal state, all demand service and commitment.
"""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from torch import nn
from .benchmark_native_dr_thermal_distill import get,plan,move_screened
from .benchmark_native_dr_thermal import (
    p,source,storage,metrics,build_uc_model,down_room,room_path,send_path,
    T,U,V,SL,O,WI,WW,SO,SW,TF,
)
from .benchmark_native_decoder import H,HQ,HE,HC

@njit(cache=True)
def move(q0,f0,st,par,rr,ix,allow_advance):
    q,f=q0.copy(),f0.copy()
    dt=par[0];nt=q.shape[2];n=len(st)
    saved=0.;shifted=0.;count=0
    spill=(O,WW,SW) if par[6]>=par[4] else (WW,SW,O)
    order=np.argsort(st[:,TF])[::-1]
    for k in order:
        if st[k,TF]<0.:continue
        for to in range(nt):
            if down_room(q,st,k,to,to+1)<.05:continue
            for ri in ix[k]:
                if ri<0:break
                dest=rr[ri];h=int(dest[0,0])
                if st[h,HE]<.05:continue
                room=min(st[h,HC]-q[H,h,to],down_room(q,st,k,to,to+1),room_path(f,dest,to))
                if room<.05:continue
                # Donor candidates ordered by distance then earlier before later.
                for lag in range(1,nt):
                    if room<.05:break
                    for direction in (-1,1):
                        old=to+direction*lag
                        if old<0 or old>=nt or (direction==1 and not allow_advance):continue
                        if q[H,h,old]<.05:continue
                        available=min(q[H,h,old],room)
                        if old<to:
                            for t in range(old,to):
                                available=min(available,(st[h,HE]-q[HQ,h,t])/dt)
                        else:
                            for t in range(to,old):
                                available=min(available,q[HQ,h,t]/dt)
                        if available<.05:continue
                        for sj in ix[h]:
                            if sj<0 or available<.05:break
                            route=rr[sj];s=int(route[0,0])
                            if q[O,s,old]+q[WW,s,old]+q[SW,s,old]<.05:continue
                            for w in spill:
                                margin=st[k,TF]+(par[6] if w==O else par[4])
                                if margin<=0:continue
                                x=min(available,q[w,s,old],room_path(f,route,old))
                                if x<.05:continue
                                q[H,h,old]-=x;q[H,h,to]+=x;q[T,k,to]-=x
                                q[w,s,old]-=x
                                if w==WW:q[WI,s,old]+=x
                                if w==SW:q[SO,s,old]+=x
                                if old<to:
                                    for t in range(old,to):q[HQ,h,t]+=dt*x
                                else:
                                    for t in range(to,old):q[HQ,h,t]-=dt*x
                                send_path(f,route,old,x);send_path(f,dest,to,x)
                                saved+=dt*x*margin;shifted+=dt*x;count+=1
                                available-=x;room-=x
    return q,f,saved,shifted,count

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",required=True,type=Path)
    a.add_argument("--cohort",type=Path)
    opt=a.parse_args();opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1);logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads((opt.cohort or p.ROOT/"native_ramp_v1/cohort.json").read_bytes())["test"]
    rows=[]
    for i,r in enumerate(pool):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():rows.append(json.loads(dst.read_bytes()));continue
        d,c,b,rr,ix=source(net,recipes,r);base,_=storage(c,b,rr,ix)
        q,f,blocks,g,_,_=move_screened(*get(c,base,rr),ix,True)
        ctl=plan(base,q,f,blocks,g)
        arms=dict(base=metrics(c,ctl,0));m=build_uc_model(d)
        for label in (("delay","both") if i%2==0 else ("both","delay")):
            times=[]
            for j in range(3):
                ta=perf_counter();x,nf,g,water,moves=move(q,f,c.st,c.costs,rr,ix,label=="both")
                times.append(perf_counter()-ta)
            assert np.array_equal(x[[SL,U,V]],q[[SL,U,V]])
            assert np.array_equal(x[HQ,:,-1],q[HQ,:,-1])
            pp=(ctl[0]-g,ctl[1],x,ctl[3],nf,ctl[5])
            arms[label]=dict(metrics(c,pp,float(np.median(times[1:]))),moves=int(moves),
                             water_mwh=float(water),audit=p.audit_physical(d,pp,model=m))
        rec=dict(r,**arms);tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,[(k,round(arms[k]["eur"]-arms["base"]["eur"]),arms[k]["moves"]) for k in ("delay","both")],flush=True)
    sm=dict(n=len(rows),max_audit=max(r[k]["audit"] for r in rows for k in ("delay","both")))
    for u,v in (("delay","base"),("both","base"),("both","delay")):
        d=sm[u+"_"+v]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r[u][k]-r[v][k] for r in rows])
            d[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),wins=int(np.sum(z< -1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(sm,indent=2));print(json.dumps(sm),flush=True)

if __name__=="__main__":main()
