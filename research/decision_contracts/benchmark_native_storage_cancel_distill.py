"""Distill where to cancel storage cycles at a matched zone budget."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from torch import nn
from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_storage_thermal_distill import source,encode
from .benchmark_native_storage_thermal_shared_paths import shared
from .benchmark_native_storage_cancel import reverse_room,prepare,thermal_room,room_path,send_path,WW,SW,WI,SO,C,B,Q,P,PD,PQ,BC,BR,PC,PR,T,U,TF,SL


@njit(cache=True)
def cancel_mask(q0,f0,st,par,rr,ix,thermal,mask):
    q,f=q0.copy(),f0.copy()
    dt,spill=par[0],par[4]
    gain=0.;moves=0
    n,H=q[T].shape
    eps=.05
    by_zone=np.zeros(n)
    for z in range(n):
        if mask is not None and not mask[z]:continue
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
                                    avail-=amount; moves+=1;gain+=dt*per*amount;by_zone[z]+=dt*per*amount
                                    if avail<eps:break
    return q,f,gain,moves,by_zone



@njit(cache=True)
def features(x,f,st,rr,ix):
    n,H=x[T].shape
    summed=np.empty((n,7))
    charge=np.zeros(n); allowable=np.zeros(n)
    for z in range(n):
        best=0.; cumulative=0.; later=0.; gross=0.
        for h in range(H):
            dis=x[B,z,h]+x[PD,z,h]
            if dis>.05:
                room=0.
                for ri in ix[z]:
                    if ri<0:break
                    sr=rr[ri];j=int(sr[0,0])
                    room+=max(0.,min(room_path(f,sr,h),x[WW,j,h]+x[SW,j,h]))
                later+=min(dis,room)
                best=max(best,min(cumulative,dis,room))
            cumulative+=x[C,z,h]+x[P,z,h]
            gross+=dis
        charge[z]=cumulative
        allowable[z]=later
        summed[z,0]=np.log1p(cumulative);summed[z,1]=np.log1p(gross)
        summed[z,2]=np.log1p(later);summed[z,3]=np.log1p(best)
        summed[z,4]=np.log1p(max(st[z,BC],st[z,PC]))
        summed[z,5]=np.log1p(x[Q,z].max());summed[z,6]=np.log1p(x[PQ,z].max())
    return summed,charge,allowable

def anchor(net,recipes,rank,ck,r):
    data,c,q=source(net,recipes,rank,ck,r)
    _,(q,_)=shared(c,q)
    return data,c,q

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        p.add_argument("--"+a,type=Path,required=True)
    p.add_argument("--cap",type=int,default=16)
    o=p.parse_args()
    o.out.mkdir(parents=True,exist_ok=True)
    tr=o.out/"train"
    tr.mkdir(exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.manual_seed(85426)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(o.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    pool=json.loads(o.cohort.read_bytes())
    X=[];Y=[]
    assert not {r["scenario_id"] for r in pool["dev"]}&{r["scenario_id"] for r in pool["test"]}
    for i,r in enumerate(pool["dev"]):
        dst=tr/(r["scenario_id"]+".npz")
        if not dst.exists():
            _,c,q=anchor(net,recipes,rank,ck,r)
            rr,ix=prepare(c,4)
            x,a,b=features(q[2],q[4],c.st,rr,ix)
            pred,cap=encode(x,a,b,False)
            _,_,_,_,savings=cancel_mask(q[2],q[4],c.st,c.costs,rr,ix,False,None)
            ids=(cap>.05)
            np.savez_compressed(dst,x=pred[ids],y=savings[ids])
        with np.load(dst) as s0:
            X.append(s0["x"]); Y.append(s0["y"])
        print("train",i+1,flush=True)
    X=torch.from_numpy(np.concatenate(X)).float()
    Y=torch.from_numpy(np.log1p(np.concatenate(Y))).float()
    mu=X.mean(0);sd=X.std(0).clamp(min=.1)
    X=(X-mu)/sd
    model=nn.Sequential(nn.Linear(X.shape[1],24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
    optim=torch.optim.AdamW(model.parameters(),lr=.004)
    for _ in range(35):
        for j in torch.randperm(len(Y)).split(128):
            optim.zero_grad()
            e=nn.functional.smooth_l1_loss(model(X[j]).flatten(),Y[j],reduction="none")
            loss=(e*torch.where(Y[j]>1.e-7,3.,1.)).mean()
            loss.backward()
            optim.step()
    model.eval()
    torch.save(dict(state=model.state_dict(),mu=mu,sd=sd),o.out/"checkpoint.pt")
    rows=[]
    arms=("full","physical","student","programmed","student_programmed")
    for i,r in enumerate(pool["test"]):
        dst=o.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=anchor(net,recipes,rank,ck,r)
        builder=d.build_uc_model(data)
        rec=dict(r)
        rec["base"]=dict(d.metrics(c,q,0.),moves=0,audit=d.audit_physical(data,q,model=builder))
        k=i%len(arms)
        for arm in arms[k:]+arms[:k]:
            times=[]
            for _ in range(4):
                t=perf_counter()
                rr,ix=prepare(c,4)
                mask=None
                count=None
                if arm!="full":
                    x,a,b=features(q[2],q[4],c.st,rr,ix)
                    f,cap=encode(x,a,b,"programmed" in arm)
                    if arm.startswith("student"):
                        with torch.inference_mode():
                            score=model((torch.from_numpy(f)-mu)/sd).flatten().numpy()
                    else:
                        score=cap*np.maximum(c.st[:,BC],c.st[:,PC])
                    ids=np.flatnonzero(cap>.05)
                    selected=ids[np.argsort(-score[ids],kind="stable")[:o.cap]]
                    count=len(selected)
                    mask=np.zeros(len(cap),dtype=bool)
                    mask[selected]=True
                x,f,g,k,sg=cancel_mask(q[2],q[4],c.st,c.costs,rr,ix,False,mask)
                plan=(q[0]-g,q[1],x,q[3],f,q[5])
                times.append(perf_counter()-t)
            rec[arm]=dict(d.metrics(c,plan,float(np.median(times[1:]))),moves=int(k),zones=count,
                         audit=d.audit_physical(data,plan,model=builder))
        for a,b in (("programmed","physical"),("student_programmed","student")):
            for k in ("eur","ens","direct_co2_t","moves"):
                if abs(rec[a][k]-rec[b][k])>=1.e-6: print("programmed_difference",i+1,a,k,rec[a][k]-rec[b][k],flush=True)
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print("test",i+1,[(a,rec[a]["zones"],round(rec[a]["eur"]-rec["base"]["eur"])) for a in arms],flush=True)
        rows.append(rec)
    rep={"n":len(rows),"cap":o.cap,"train_rows":len(Y),"train_positive":int((Y>1.e-7).sum()),
         "max_audit":max(r[a]["audit"] for r in rows for a in ("base",)+arms)}
    for a,b in (("full","base"),("physical","full"),("student","full"),("student","physical"),
                ("programmed","physical"),("student_programmed","student")):
        ab=rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","cycle_mwh"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            ab[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                       wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (o.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
