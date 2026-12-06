"""Learn where to discharge storage from feasible rule targets, not MILP labels."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from torch import nn
from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_storage_thermal as s
from .benchmark_native_decoder import T,U,TF,WW,SW,C,B,P,PD,BP,PP
from .benchmark_native_commit_route import room_path

@njit(cache=True)
def raw_features(q,f,st,rr,ix):
    n,H=q[T].shape
    before=np.zeros((n,H))
    sp=q[WW]+q[SW]
    for k in range(n):
        best=0.
        for h in range(H-1):
            value=0.
            for ri in ix[k]:
                if ri<0:break
                route=rr[ri]; j=int(route[0,0])
                value+=min(sp[j,h],max(0.,room_path(f,route,h)))
            best=max(best,value)
            before[k,h+1]=best
    ids=np.empty((n*H,2),dtype=np.int64)
    x=np.zeros((n*H,9))
    u=np.zeros(n*H);v=np.zeros(n*H)
    count=0
    for h in range(1,H):
        for k in range(n):
            room=s.thermal_room(q,st,k,h)
            if room<.05:continue
            tot=0.;peak=0.;earlier=0.;num=0
            for ri in ix[k]:
                if ri<0:break
                route=rr[ri];j=int(route[0,0])
                head=(max(0.,st[j,BP]-q[B,j,h]) if q[C,j,h]<1.e-9 else 0.)
                head+=(max(0.,st[j,PP]-q[PD,j,h]) if q[P,j,h]<1.e-9 else 0.)
                amount=min(head,max(0.,room_path(f,route,h)),before[j,h])
                if amount<=0.:continue
                tot+=amount;peak=max(peak,amount);earlier=max(earlier,before[j,h]);num+=1
            if tot<.05:continue
            ids[count,0]=k;ids[count,1]=h
            x[count,0]=np.log1p(room);x[count,1]=np.log1p(tot)
            x[count,2]=np.log1p(peak);x[count,3]=np.log1p(earlier)
            x[count,4]=np.log1p(num);x[count,5]=h/H
            x[count,6]=np.log1p(st[k,TF]);x[count,7]=np.log1p(q[T,k,h])
            x[count,8]=np.log1p(q[T,k].sum())
            u[count]=room;v[count]=tot
            count+=1
    return ids[:count],x[:count],u[:count],v[:count]

W=np.array([[1.,0.],[1.,-1.]])
R=np.array([1.,-1.])
W.setflags(write=False);R.setflags(write=False)

def encode(x,u,v,program):
    if program:
        shared=np.maximum(0.,np.maximum(0.,np.column_stack((u,v))@W.T)@R)
    else:
        shared=np.minimum(u,v)
    return np.column_stack((x,np.log1p(shared))).astype(np.float32),shared

def source(net,recipes,rank,ck,row):
    data,c,b,z,tr=d.base(net,row)
    ref=d.tail(c,b,z,recipes,tr)
    q=ref
    chosen,_=d.select("batched_learned",c,b,z,tr,rank,ck["mu"],ck["sd"],"two")
    for raw,v in chosen:
        candidate=d.tail(c,raw,v,recipes,tr)
        if d.safe(c,ref,candidate) and candidate[0]<q[0]-1.e-7:q=candidate
    return data,c,q

def run(c,q,rr,ix,mask):
    z,f,g,k=s.bridge4(q[2],q[4],c.st,c.costs,rr,ix,True,mask)
    return (q[0]-g,q[1],z,q[3],f,q[5]),int(k)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        p.add_argument("--"+a,type=Path,required=True)
    p.add_argument("--cap",type=int,default=48)
    p.add_argument("--frozen",type=Path)
    o=p.parse_args()
    o.out.mkdir(parents=True,exist_ok=True)
    data_dir=o.out/"train"
    data_dir.mkdir(exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.manual_seed(85422)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(o.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    pool=json.loads(o.cohort.read_bytes())
    assert not {r["scenario_id"] for r in pool["dev"]}&{r["scenario_id"] for r in pool["test"]}
    if o.frozen is None:
        feats=[]; labels=[]
        for i,r in enumerate(pool["dev"]):
            path=data_dir/(r["scenario_id"]+".npz")
            if not path.exists():
                _,c,q=source(net,recipes,rank,ck,r)
                rr,ix=s.prepare(c,4)
                ids,x,u,v=raw_features(q[2],q[4],c.st,rr,ix)
                features,_=encode(x,u,v,False)
                teacher,_=run(c,q,rr,ix,None)
                y=(q[2][T]-teacher[2][T])[ids[:,0],ids[:,1]]
                np.savez_compressed(path,x=features,y=np.maximum(0.,y))
            with np.load(path) as a:
                feats.append(a["x"]); labels.append(a["y"])
            print("train",i+1,flush=True)
        X=torch.from_numpy(np.concatenate(feats))
        y=torch.from_numpy(np.log1p(np.concatenate(labels))).float()
        mu=X.mean(0); sd=X.std(0).clamp(min=.1)
        X=(X-mu)/sd
        model=nn.Sequential(nn.Linear(X.shape[1],24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
        optim=torch.optim.AdamW(model.parameters(),lr=.004)
        for _ in range(28):
            for ix in torch.randperm(len(X)).split(256):
                optim.zero_grad()
                pred=model(X[ix]).flatten()
                loss=(nn.functional.smooth_l1_loss(pred,y[ix],reduction="none")*torch.where(y[ix]>1.e-7,4.,1.)).mean()
                loss.backward()
                optim.step()
        model.eval()
        torch.save(dict(state=model.state_dict(),mu=mu,sd=sd),o.out/"checkpoint.pt")
    else:
        state=torch.load(o.frozen,weights_only=True)
        mu,sd=state["mu"],state["sd"]
        model=nn.Sequential(nn.Linear(len(mu),24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
        model.load_state_dict(state["state"])
        model.eval()
        y=torch.empty(0)
    rows=[]; arms=("full","physical","student","programmed","student_programmed")
    for i,r in enumerate(pool["test"]):
        dst=o.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=source(net,recipes,rank,ck,r)
        builder=d.build_uc_model(data)
        rec=dict(r)
        rec["base"]=dict(d.metrics(c,q,0.),moves=0,audit=d.audit_physical(data,q,model=builder))
        k=i%len(arms)
        for arm in arms[k:]+arms[:k]:
            times=[]
            for _ in range(4):
                t=perf_counter()
                rr,ix=s.prepare(c,4)
                mask=None; count=None
                if arm!="full":
                    ids,x,u,v=raw_features(q[2],q[4],c.st,rr,ix)
                    f,shared=encode(x,u,v,"programmed" in arm)
                    if arm.startswith("student"):
                        with torch.inference_mode():
                            score=model((torch.from_numpy(f)-mu)/sd).flatten().numpy()
                    else:
                        score=shared*(c.st[ids[:,0],TF]+c.costs[4])
                    selected=ids[np.argsort(-score,kind="stable")[:o.cap]]
                    count=len(selected)
                    mask=np.zeros(q[2][T].shape,dtype=bool)
                    mask[selected[:,0],selected[:,1]]=True
                plan,moves=run(c,q,rr,ix,mask)
                times.append(perf_counter()-t)
            rec[arm]=dict(d.metrics(c,plan,float(np.median(times[1:]))),moves=moves,targets=count,
                          audit=d.audit_physical(data,plan,model=builder))
        for a,b in (("programmed","physical"),("student_programmed","student")):
            for k in ("eur","ens","direct_co2_t","moves"):
                assert abs(rec[a][k]-rec[b][k])<1.e-6
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print("test",i+1,[(a,rec[a]["moves"],round(rec[a]["eur"]-rec["base"]["eur"])) for a in arms],flush=True)
        rows.append(rec)
    rep={"n":len(rows),"cap":o.cap,"train_rows":len(y),"train_positive":int((y>1.e-7).sum()),
         "max_audit":max(r[a]["audit"] for r in rows for a in ("base",)+arms)}
    for a,b in (("full","base"),("physical","full"),("student","full"),("student","physical"),
                ("programmed","physical"),("student_programmed","student")):
        ab=rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            ab[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                       wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (o.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
