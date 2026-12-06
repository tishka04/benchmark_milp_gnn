"""Native development: residual storage on the frozen learned ranker and latest retained pipeline."""
from pathlib import Path
import argparse,json
from time import perf_counter
import numpy as np
from numba import njit
import torch
from torch import nn
from . import benchmark_native_commit_prune as p
from . import benchmark_native_weight_order as w
from . import benchmark_native_fixed_substitution as r
from .benchmark_native_weight_programmed import execute
from .benchmark_native_storage import metrics,shift
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_decoder import SL,O,WW,SW,WI,SO,C,B,Q,BM,P,PD,PQ,PM,BP,BE,BC,BR,PP,PE,PC,PR
from src.milp.model import build_uc_model

@njit(cache=True)
def bridge4(q0,f0,st,par,rr,ix,allow,target=None):
    q,f=q0.copy(),f0.copy()
    dt,voll,spill,over=par[0],par[3],par[4],par[6]
    gain=0.;moves=0
    for late in range(1,q.shape[2]):
        for k in range(len(st)):
            if q[SL,k,late]<.05 or (target is not None and not target[k,late]):continue
            for di in ix[k]:
                if di<0 or q[SL,k,late]<.05:break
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
                        end=min(power-q[dis,z,late],q[SL,k,late],room_path(f,dest,late))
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
                            for si in (O,WW,SW):
                                x=min(cap,q[si,j,early],room_path(f,sr,early))
                                unit=ratio*voll+(over if si==O else spill)-cycle*(1+ratio)
                                if x<.05 or unit<=0.:continue
                                q[si,j,early]-=x
                                if si==WW:q[WI,j,early]+=x
                                if si==SW:q[SO,j,early]+=x
                                q[ch,z,early]+=x;q[dis,z,late]+=x*ratio
                                q[mode,z,early]=1.;q[mode,z,late]=0.
                                for h in range(early,late):
                                    q[soc,z,h]+=dt*ec*x*ret**(h-early)
                                q[SL,k,late]=max(0.,q[SL,k,late]-ratio*x)
                                send_path(f,sr,early,x);send_path(f,dest,late,x*ratio)
                                gain+=dt*x*unit
                                cap-=x;moves+=1
                                if cap<.05:break
    return q,f,gain,moves

def incoming(route,n):
    ids=[np.flatnonzero(route[:,1]==i) for i in range(n)]
    ix=np.full((n,max(map(len,ids))),-1,dtype=np.int64)
    for i,k in enumerate(ids):
        ix[i,:len(k)]=k[np.argsort(np.where(route[k,2]<0,0,np.where(route[k,5]<0,1,2)),kind="stable")]
    return ix

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True);a.add_argument("--limit",type=int)
    o=a.parse_args();o.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads((p.ROOT/"native_ramp_v1/cohort.json").read_bytes())["test"][:o.limit]
    data=[]
    for i,row in enumerate(pool):
        dest=o.out/(row["scenario_id"]+".json")
        if dest.exists():
            data.append(json.loads(dest.read_bytes()));continue
        d,c,raw,trim=p.anchor(net,Path(row["path"]))
        assert d.scenario_id==row["scenario_id"]
        _,_,plan,rr,ix,order=w.pipeline(net,recipes,row)
        latest,_=execute(r.move,c,plan,rr,ix,order)
        r2=p.paths(c);ix2=incoming(r2,len(c.st))
        anchors={"learned":raw,"retained":latest}
        arms={}
        for name,base in anchors.items():
            arms[name]={"base":(base,0.,0)}
            for arm in (("fixed4","switch2","switch4") if i%2==0 else ("switch4","switch2","fixed4")):
                time=[]
                for _ in range(3):
                    t=perf_counter()
                    z=shift(base[2],base[4],c.st,c.costs,r2,ix2,True) if arm=="switch2" else bridge4(base[2],base[4],c.st,c.costs,rr,ix,arm=="switch4")
                    time.append(perf_counter()-t)
                q,f,s,k=z
                assert np.all(q[SL]<=base[2][SL]+1.e-7)
                result=(base[0]-s,q[SL].sum()*c.costs[0],q,base[3],f,base[5])
                arms[name][arm]=(result,float(np.median(time[1:])),int(k))
        mod=build_uc_model(d)
        rec=dict(row)
        for group,vals in arms.items():
            rec[group]={k:dict(metrics(c,res,t),moves=n,audit=p.audit_physical(d,res,model=mod)) for k,(res,t,n) in vals.items()}
        tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dest);data.append(rec)
        print(i+1,row["scenario_id"],[(g,round(rec[g]["base"]["ens"]),round(rec[g]["switch4"]["ens"])) for g in arms],flush=True)
    summary={}
    for g in ("learned","retained"):
        summary[g]={}
        for v,a in (("fixed4","base"),("switch2","base"),("switch4","base"),("switch4","switch2")):
            summary[g][v+"_"+a]={}
            for k in ("eur","eur_excl_ens","ens","direct_co2_t","seconds"):
                x=np.array([rec[g][v][k]-rec[g][a][k] for rec in data])
                summary[g][v+"_"+a][k]=dict(med=float(np.median(x)),mean=float(np.mean(x)),p90=float(np.quantile(x,.9)),wins=int(np.sum(x< -1.e-6)),ties=int(np.sum(np.abs(x)<=1.e-6)))
    (o.out/"summary.json").write_text(json.dumps(dict(n=len(data),summary=summary,max_audit=max(v["audit"] for z in data for g in ("learned","retained") for v in z[g].values())),indent=2))
    print(json.dumps(summary),flush=True)

if __name__=="__main__":main()
