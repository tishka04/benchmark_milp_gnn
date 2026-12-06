"""Distill the order of storage and recovered DR from solver-free service trials."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_bridge_dr as shutdown
from .benchmark_native_shutdown_storage_bridge import bridge4
from .benchmark_native_shutdown_bridge_reverse import recharge_later
from .benchmark_native_storage_thermal_distill import encode
from .benchmark_native_decoder import SL,DS,DX,DA,DB,DM,D,Q,PQ,BP,PP,B,PD,C,P,BE,PE,WW,SW,O

ARMS=("storage_first","dr_first","physical","student","programmed_student")

def suite(c,q,paths,dr_first,mask=None):
    x,f,block=q[2],q[4],q[3]
    rr,ix=paths
    if mask is not None:
        x=x.copy()
        x[SL]*=mask
        before=x[SL].copy()
    total=0.;moves=0
    for stage in (("DR","FWD","REV") if dr_first else ("FWD","REV","DR")):
        if np.max(x[SL])<.05:
            break
        if stage=="DR":
            x,f,block,g,m=shutdown.deferral(x,f,block,c.st,c.dyn,c.costs,c.block,c.dr_cost,rr,ix)
        elif stage=="FWD":
            x,f,g,m=bridge4(x,f,c.st,c.costs,rr,ix,True)
        else:
            x,f,g,m=recharge_later(x,f,c.st,c.costs,rr,ix)
        total+=g;moves+=m
    if mask is not None:
        assert np.all(x[SL]<=before+1.e-9)
        x[SL][~mask]=q[2][SL][~mask]
    ens=float(c.costs[0]*x[SL].sum())
    assert np.all(x[SL]<=q[2][SL]+1.e-9)
    assert np.array_equal(x[[DB,Q,PQ],:,-1],q[2][[DB,Q,PQ],:,-1])
    return (q[0]-total,ens,x,block,f,q[5]),moves

def features(c,q,mask,programmed):
    x=q[2]
    ens=x[SL] if mask is None else x[SL]*mask
    pos=ens>.05
    H=ens.shape[1];t=np.arange(H)
    spill=x[WW]+x[SW]+x[O]
    future=np.maximum.accumulate(spill[:,::-1],axis=1)[:,::-1]
    past=np.maximum.accumulate(spill,axis=1)
    dr=np.where((x[DX]<1.e-9)&(t[None,:]<H-1),np.maximum(0.,c.dyn[:,:,5]-x[DS]),0.)
    dr=np.where(((x[DA].sum(axis=1)<c.st[:,DM])[:,None])|(x[DA]>.5),dr,0.)
    dr=np.minimum(dr,np.maximum(0.,np.c_[future[:,1:],np.zeros(len(ens))]))
    rr=np.where(x[C] < 1.e-9,np.minimum(np.maximum(0.,c.st[:,BP,None]-x[B]),x[Q]*c.costs[8]/c.costs[0]),0.)
    rr+=np.where(x[P] < 1.e-9,np.minimum(np.maximum(0.,c.st[:,PP,None]-x[PD]),x[PQ]*c.costs[10]/c.costs[0]),0.)
    dcover=float(np.minimum(dr,ens).sum())
    rcover=float(np.minimum(rr,ens).sum())
    need=float(ens.sum())
    F=[np.log1p(need),np.log1p(ens.max()),np.log1p(pos.sum()),
       float((ens*t[None,:]).sum()/max(1.,need)/H),
       np.log1p(dcover),np.log1p(rcover),np.log1p((future*pos).sum()),
       np.log1p((past*pos).sum()),np.log1p(spill.sum()),np.log1p((q[5][1]).sum())]
    Y,_=encode(np.array([F]),np.array([need]),np.array([float(dr[pos].sum())]),programmed)
    return Y.astype(np.float32),dcover,rcover

def choice(c,q,arm,weights):
    if np.max(q[2][SL])<.05:
        return q,0,False
    paths=s.prepare(c,8)
    if arm in ("storage_first","dr_first"):
        pick=arm=="dr_first"
    else:
        F,dc,rc=features(c,q,None,arm=="programmed_student")
        if arm=="physical":
            pick=dc>=1.15*rc+10.
        else:
            mu,sd,w1,b1,w2,b2=weights
            score=float((np.maximum(0.,((F-mu)/sd)@w1.T+b1)@w2.T+b2)[0,0])
            pick=score>.10
    z,m=suite(c,q,paths,pick)
    return z,m,pick

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("train","development","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    opt=parser.parse_args()
    train,dev=(json.loads(p.read_bytes())["test"] for p in (opt.train,opt.development))
    assert not {r["scenario_id"] for r in train}&{r["scenario_id"] for r in dev}
    cache=opt.out/"labels";cache.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(63011);torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()

    def base(row):
        data,c,q=s.plan(net,recipes,rank,ck,row,"mixed");q,*_=s.apply(c,q,"cover",128)
        q,*_=shutdown.combined(c,q,64)
        return data,c,q

    X,Y,W=[],[],[]
    for i,r in enumerate(train):
        dst=cache/(r["scenario_id"]+".npz")
        if not dst.exists():
            _,c,q=base(r);paths=s.prepare(c,8)
            rng=np.random.default_rng(5764+i)
            shape=q[2][SL].shape
            horizon=np.arange(shape[1])[None,:]
            groups=np.indices(shape)[0]
            masks=[np.ones(shape,bool),np.broadcast_to(horizon<12,shape),
                   np.broadcast_to(horizon>=12,shape),groups%2==0,groups%2==1]
            for keep in (.4,.6,.8):
                for _ in range(10):
                    masks.append(rng.random(shape)<keep)
            xx=[];yy=[];ww=[]
            for mask in masks:
                if np.max(q[2][SL]*mask)<.05:
                    continue
                a,_=suite(c,q,paths,False,mask)
                b,_=suite(c,q,paths,True,mask)
                delta=a[1]-b[1]
                if abs(delta)<.05 and abs(a[0]-b[0])<1.:
                    continue
                F,_,_=features(c,q,mask,False)
                xx.append(F[0]);yy.append(float(delta>.05 or (abs(delta)<=.05 and b[0]<a[0])))
                ww.append(float(1.+np.log1p(abs(delta))))
            tmp=dst.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,x=np.array(xx,dtype=np.float32).reshape(-1,11),
                                y=np.array(yy,dtype=np.float32),w=np.array(ww,dtype=np.float32))
            tmp.replace(dst)
        with np.load(dst) as v:
            X.append(v["x"]);Y.append(v["y"]);W.append(v["w"])
        print("train",i+1,len(Y[-1]),int(np.sum(Y[-1])),flush=True)
    X,Y,W=(torch.from_numpy(np.concatenate(z)) for z in (X,Y,W))
    assert len(Y)>0 and torch.any(Y==0) and torch.any(Y==1)
    mu,sd=X.mean(0),X.std(0).clamp(min=.1);X=(X-mu)/sd
    model=nn.Sequential(nn.Linear(X.shape[1],16),nn.ReLU(),nn.Linear(16,1))
    optim=torch.optim.AdamW(model.parameters(),lr=.004)
    for _ in range(55):
        for j in torch.randperm(len(Y)).split(128):
            optim.zero_grad()
            loss=nn.functional.binary_cross_entropy_with_logits(model(X[j]).flatten(),Y[j],weight=W[j])
            loss.backward();optim.step()
    model.eval()
    weights=tuple(w.detach().numpy().astype(np.float64) for w in (mu,sd,*model.parameters()))
    np.savez(opt.out/"checkpoint.npz",mu=weights[0],sd=weights[1],w1=weights[2],b1=weights[3],w2=weights[4],b2=weights[5])
    rows=[]
    for i,r in enumerate(dev):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=base(r);builder=d.build_uc_model(data);rec=dict(r)
        k=i%len(ARMS)
        for arm in ARMS[k:]+ARMS[:k]:
            ts=[]
            for _ in range(4):
                t=perf_counter();z,n,pick=choice(c,q,arm,weights);ts.append(perf_counter()-t)
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),moves=n,dr_first=bool(pick),
                          audit=d.audit_physical(data,z,model=builder))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst);rows.append(rec)
        print("dev",i+1,[(a,round(rec[a]["ens"]-rec["storage_first"]["ens"],1)) for a in ARMS],flush=True)
    report=dict(n=len(rows),train_rows=len(Y),train_dr_first=int(Y.sum()),
                max_audit=max(r[a]["audit"] for r in rows for a in ARMS))
    for a,b in (("dr_first","storage_first"),("physical","storage_first"),("student","storage_first"),
                ("student","physical"),("programmed_student","student")):
        report[a+"__"+b]={}
        for key in ("eur","eur_excl_ens","ens","direct_co2_t","seconds"):
            z=np.array([r[a][key]-r[b][key] for r in rows])
            report[a+"__"+b][key]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                       wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
