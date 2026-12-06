"""Native thermal displacement using demand deferral and full later recovery."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from torch import nn
from . import benchmark_native_commit_prune as p
from .benchmark_native_storage_distill import source,apply as storage
from .benchmark_native_storage import metrics
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_fixed_substitution import down_room
from .benchmark_native_decoder import T,U,V,DS,DX,DB,DA,SL,O,WI,WW,SO,SW,DM,DR,TF
from src.milp.model import build_uc_model

@njit(cache=True)
def move(q0,f0,b0,st,dyn,par,bc,prices,rr,ix,allow):
    q,f,blocks=q0.copy(),f0.copy(),b0.copy()
    dt,spill,over=par[0],par[4],par[6]
    active=q[DA].sum(axis=1)
    nt=q.shape[2];saved=0.;shifted=0.;edits=0
    by_price=np.argsort(prices)
    by_spill=(O,WW,SW) if over>=spill else (WW,SW,O)
    for t in range(nt-1):
        for k in range(len(st)):
            if down_room(q,st,k,t,t+1)<.05:continue
            for di in ix[k]:
                if di<0:break
                dest=rr[di];j=int(dest[0,0])
                if q[DX,j,t]>1.e-9:continue
                if q[DA,j,t]<.5 and (not allow or active[j]>=st[j,DM]-1.e-9):continue
                cap=dyn[j,t,5];ramp=st[j,DR]
                if t>0:cap=min(cap,q[DS,j,t-1]+ramp)
                cap=min(cap,q[DS,j,t+1]+ramp)
                left=min(cap-q[DS,j,t],down_room(q,st,k,t,t+1),room_path(f,dest,t))
                for late in range(t+1,nt):
                    threshold=.05 if q[DA,j,t]>.5 else .1
                    if left<threshold:break
                    if q[DA,j,late]>.5:continue
                    recovery=max(0.,dyn[j,late,5]*par[11]-q[DX,j,late])
                    if recovery<threshold:continue
                    for si in ix[j]:
                        if si<0 or min(left,recovery)<.05:break
                        src=rr[si];s=int(src[0,0])
                        for waste in by_spill:
                            for bb in by_price:
                                threshold=.05 if q[DA,j,t]>.5 else .1
                                x=min(left,recovery,q[waste,s,late],room_path(f,src,late),bc[j,t,bb]-blocks[j,t,bb])
                                gain=st[k,TF]-prices[bb]+(over if waste==O else spill)
                                if x<threshold or gain<=0:continue
                                if q[DA,j,t]<.5:q[DA,j,t]=1.;active[j]+=1.
                                blocks[j,t,bb]+=x
                                q[DS,j,t]+=x;q[DX,j,late]+=x;q[T,k,t]-=x
                                q[waste,s,late]-=x
                                if waste==WW:q[WI,s,late]+=x
                                if waste==SW:q[SO,s,late]+=x
                                for h in range(t,late):q[DB,j,h]+=dt*x
                                send_path(f,dest,t,x);send_path(f,src,late,x)
                                saved+=dt*x*gain;shifted+=dt*x;edits+=1
                                left-=x;recovery-=x
                            if min(left,recovery)<.05:break
    return q,f,blocks,saved,shifted,edits

def short(rr,ix):
    ans=np.full_like(ix,-1)
    for k,row in enumerate(ix):
        z=row[row>=0]; z=z[rr[z,3,0]<0]
        ans[k,:len(z)]=z
    return ans

def evaluate(c,base,rr,ix,allow):
    q,f,blocks,gain,shift,events=move(base[2],base[4],base[3],c.st,c.dyn,c.costs,c.block,c.dr_cost,rr,ix,allow)
    assert np.array_equal(q[[SL,U,V]],base[2][[SL,U,V]])
    assert np.array_equal(q[DB,:,-1],base[2][DB,:,-1])
    return (base[0]-gain,base[1],q,blocks,f,base[5]),dict(shifted_mwh=float(shift),edits=int(events))

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True);a.add_argument("--cohort",type=Path)
    opt=a.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads((opt.cohort or p.ROOT/"native_ramp_v1/cohort.json").read_bytes())["test"]
    rows=[]
    for i,row in enumerate(pool):
        dest=opt.out/(row["scenario_id"]+".json")
        if dest.exists():rows.append(json.loads(dest.read_bytes()));continue
        d,c,b,rr,ix=source(net,recipes,row);base,_=storage(c,b,rr,ix)
        mod=build_uc_model(d)
        r2=short(rr,ix);arms={}
        for arm in (("fixed4","switch2","switch4") if i%2==0 else ("switch4","switch2","fixed4")):
            ti=[]
            for j in range(3):
                t=perf_counter();q,m=evaluate(c,base,rr,r2 if arm=="switch2" else ix,arm!="fixed4");ti.append(perf_counter()-t)
            arms[arm]=dict(metrics(c,q,float(np.median(ti[1:]))),**m,audit=p.audit_physical(d,q,model=mod))
        rec=dict(row,base=dict(metrics(c,base,0),audit=p.audit_physical(d,base,model=mod)),**arms)
        temp=dest.with_suffix(".tmp");temp.write_text(json.dumps(rec));temp.replace(dest)
        rows.append(rec);print(i+1,round(rec["switch4"]["eur"]-rec["base"]["eur"]),round(rec["switch4"]["direct_co2_t"]-rec["base"]["direct_co2_t"]),flush=True)
    out={}
    for u,v in (("fixed4","base"),("switch2","base"),("switch4","base"),("switch4","switch2")):
        out[u+"_"+v]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([row[u][k]-row[v][k] for row in rows]);out[u+"_"+v][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.9)),wins=int(np.sum(z< -1.e-6)),ties=int(np.sum(np.abs(z)<=1.e-6)))
    out["max_audit"]=max(row[k]["audit"] for row in rows for k in ("base","fixed4","switch2","switch4"))
    (opt.out/"summary.json").write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)

if __name__=="__main__":main()
