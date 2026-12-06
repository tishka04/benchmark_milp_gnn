"""Native storage transfer targets: distil service gain into candidate selection."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from torch import nn
from . import benchmark_native_commit_prune as p
from . import benchmark_native_weight_order as w
from . import benchmark_native_fixed_substitution as r
from .benchmark_native_weight_programmed import execute
from .benchmark_native_storage import metrics
from .benchmark_native_storage_residual import bridge4
from .benchmark_native_commit_route import room_path
from .benchmark_native_decoder import SL,O,WW,SW,C,B,Q,BM,P,PD,PQ,PM,BP,BE,PP,PE
from src.milp.model import build_uc_model

@njit(cache=True)
def candidate_features(q,f,st,cost,rr,ix):
    n,t=q.shape[1:]
    ids=np.empty((n*t,2),np.int64);X=np.zeros((n*t,11));eta=np.zeros(n)
    for k in range(n):
        eta[k]=cost[7]*cost[8] if st[k,BP]>0 else cost[9]*cost[10]
    count=0
    spill=q[O]+q[WW]+q[SW]
    # Cheap per-storage conservative aggregate of upstream waste; no LP.
    src=np.zeros((n,t));avail=np.zeros((n,t));max_early=np.zeros((n,t))
    for k in range(n):
        for i in ix[k]:
            if i<0:break
            route=rr[i];z=int(route[0,0])
            for h in range(t):
                src[k,h]+=min(spill[z,h],max(0.,room_path(f,route,h)))
        for h in range(1,t):max_early[k,h]=max(max_early[k,h-1],src[k,h-1])
    for late in range(1,t):
        for k in range(n):
            need=q[SL,k,late]
            if need<.05:continue
            cnt=0.;potential=0.;furthest=0.;store_early=0.;local=0.;wire=0.
            for i in ix[k]:
                if i<0:break
                route=rr[i];z=int(route[0,0])
                room=room_path(f,route,late)
                if room<.05:continue
                head=(max(0.,st[z,BP]-q[B,z,late]) if q[C,z,late]<1.e-9 and st[z,BE]>.05 else 0.)+(max(0.,st[z,PP]-q[PD,z,late]) if q[P,z,late]<1.e-9 and st[z,PE]>.05 else 0.)
                v=min(need,room,head,max_early[z,late]*eta[z])
                if v<=.0:continue
                cnt+=1;potential+=v
                if route[3,0]>=0:furthest+=v
                if z==k:local+=v
                store_early=max(store_early,max_early[z,late])
                wire=max(wire,min(room,need))
            ids[count,0]=k;ids[count,1]=late
            X[count,0]=np.log1p(need);X[count,1]=np.log1p(potential)
            X[count,2]=np.log1p(furthest);X[count,3]=np.log1p(local)
            X[count,4]=np.log1p(cnt);X[count,5]=late/t
            X[count,6]=np.log1p(store_early);X[count,7]=np.log1p(wire)
            X[count,8]=np.log1p(spill[k,:late].sum());X[count,9]=np.log1p(q[SL,k].sum())
            X[count,10]=n/200.
            count+=1
    return ids[:count],X[:count]

def source(net,recipes,row):
    d,c,plan,rr,ix,order=w.pipeline(net,recipes,row)
    q,_=execute(r.move,c,plan,rr,ix,order)
    return d,c,q,rr,ix

def apply(c,base,rr,ix,target=None):
    q,f,s,k=bridge4(base[2],base[4],c.st,c.costs,rr,ix,True,target)
    assert np.all(q[SL]<=base[2][SL]+1.e-7)
    return (base[0]-s,q[SL].sum()*c.costs[0],q,base[3],f,base[5]),int(k)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True)
    opt=a.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(8541);torch.set_num_threads(1);logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads((p.ROOT/"native_ramp_v1/cohort.json").read_bytes())
    assert not {x["scenario_id"] for x in pool["dev"]}&{x["scenario_id"] for x in pool["test"]}
    X=[];Y=[]
    for i,row in enumerate(pool["dev"]):
        path=opt.out/(row["scenario_id"]+".npz")
        if not path.exists():
            _,c,base,rr,ix=source(net,recipes,row)
            teacher,_=apply(c,base,rr,ix)
            ids,F=candidate_features(base[2],base[4],c.st,c.costs,rr,ix)
            y=(base[2][SL]-teacher[2][SL])[ids[:,0],ids[:,1]]
            np.savez_compressed(path,feat=F,y=np.log1p(np.maximum(0.,y)))
        with np.load(path) as sd:X.append(sd["feat"]);Y.append(sd["y"])
        print("train",i+1,flush=True)
    X=torch.from_numpy(np.concatenate(X)).float(); y=torch.from_numpy(np.concatenate(Y)).float()
    mu=X.mean(0);sd=X.std(0).clamp(min=.1); XX=(X-mu)/sd
    model=nn.Sequential(nn.Linear(11,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
    optm=torch.optim.AdamW(model.parameters(),lr=.004)
    for _ in range(50):
        for batch in torch.randperm(len(X)).split(512):
            optm.zero_grad();pred=model(XX[batch]).squeeze(1)
            loss=(nn.functional.smooth_l1_loss(pred,y[batch],reduction="none")*torch.where(y[batch]>1.e-7,4.,1.)).mean()
            loss.backward();optm.step()
    model.eval()
    torch.save(dict(state=model.state_dict(),mean=mu,std=sd),opt.out/"model.pt")
    rows=[]
    for i,row in enumerate(pool["test"]):
        path=opt.out/(row["scenario_id"]+".json")
        if path.exists():rows.append(json.loads(path.read_bytes()));continue
        d,c,base,rr,ix=source(net,recipes,row);mod=build_uc_model(d)
        arms={}
        for name in (("fixed","learn","full") if i%2==0 else ("full","learn","fixed")):
            times=[]
            for rep in range(3):
                t=perf_counter()
                n=None;target=None
                if name!="full":
                    ids,x=candidate_features(base[2],base[4],c.st,c.costs,rr,ix)
                    if name=="fixed":s=x[:,1]
                    else:
                        with torch.no_grad():s=model((torch.from_numpy(x).float()-mu)/sd).ravel().numpy()
                    n=min(128,len(ids)); top=ids[np.argsort(-s,kind="stable")[:n]]
                    target=np.zeros(base[2][SL].shape,np.bool_);target[top[:,0],top[:,1]]=True
                plan,k=apply(c,base,rr,ix,target);times.append(perf_counter()-t)
            arms[name]=dict(metrics(c,plan,float(np.median(times[1:]))),moves=k,limit=n,audit=p.audit_physical(d,plan,model=mod))
        rec=dict(row,base=metrics(c,base,0),**arms)
        path.write_text(json.dumps(rec));rows.append(rec)
        print("test",i+1,[round(rec[j]["ens"],1) for j in ("base","fixed","learn","full")],flush=True)
    out={}
    for u,v in (("learn","fixed"),("learn","full"),("fixed","full"),("full","base")):
        out[u+"_"+v]={}
        for k in ("eur","eur_excl_ens","ens","direct_co2_t","seconds"):
            q=np.array([row[u][k]-row[v][k] for row in rows]);out[u+"_"+v][k]=dict(med=float(np.median(q)),p90=float(np.quantile(q,.9)),wins=int(np.sum(q< -1.e-6)),ties=int(np.sum(np.abs(q)<=1.e-6)))
    out["max_audit"]=max(row[k]["audit"] for row in rows for k in ("fixed","learn","full"))
    denom=sum(row["base"]["ens"]-row["full"]["ens"] for row in rows)
    out["service_recovery"]={k:sum(row["base"]["ens"]-row[k]["ens"] for row in rows)/denom for k in ("learn","fixed")}
    (opt.out/"summary.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out),flush=True)

if __name__=="__main__":main()
