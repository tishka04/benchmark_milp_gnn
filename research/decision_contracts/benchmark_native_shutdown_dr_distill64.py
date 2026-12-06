"""Distill both the cost and carbon benefit of shutdowns at 64 checks."""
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
from . import benchmark_native_shutdown_storage_bridge as fwd
from . import benchmark_native_shutdown_bridge_dr as rules
from .benchmark_native_decoder import T,U,V,TF,TK,SL,DB,Q,PQ,DS,DX,DA,DM,DR
from .benchmark_native_storage_thermal_distill import encode
from src.milp.defaults import THERMAL

ARMS=("physical","adaptive_physical","student","programmed_student")
BUDGET=64
CARBON_VALUE=100.

def trial(c,z,edit,rd,rb):
    k,a,b=edit
    ok,x,f,g,need=fwd.direct_prefix(z[2],z[4],c.st,c.costs,*rd,k,a,b)
    if not ok:
        return z,0.
    block=z[3]
    if need>fwd.EPS:
        x,f,h,_=fwd.bridge4(x,f,c.st,c.costs,*rb,True,x[SL]>fwd.EPS)
        if np.max(x[SL])>fwd.EPS:
            x,f,j,_=rules.recharge_later(x,f,c.st,c.costs,*rb)
            h+=j
        if np.max(x[SL])>fwd.EPS:
            x,f,block,j,_=rules.deferral(x,f,block,c.st,c.dyn,c.costs,c.block,c.dr_cost,*rb)
            h+=j
        if np.max(x[SL])>fwd.EPS:
            return z,0.
        g+=h-c.costs[3]*(need-x[SL].sum())*c.costs[0]
    if g<=fwd.EPS:
        return z,0.
    x[SL]=z[2][SL]
    assert np.array_equal(x[[DB,Q,PQ],:,-1],z[2][[DB,Q,PQ],:,-1])
    return (z[0]-g,z[1],x,block,f,z[5]),float(g)

def features(c,z,edits,coverage,programmed):
    x=z[2]
    items=[];missing=[];dr_available=[];scale=[]
    for k,i,j in edits:
        p=x[T,k,i:j]
        uncovered=np.maximum(0.,p-coverage[k,i:j])
        dr=np.maximum(0.,c.dyn[k,i:j,5]-x[DS,k,i:j])
        dr=np.where(x[DX,k,i:j]>1.e-9,0.,dr)
        dr=np.where(x[DA,k,i:j]>.5,dr,0.) if np.sum(x[DA,k])>=c.st[k,DM] else dr
        starts=c.st[k,TK]*(np.sum(x[V,k,i:j])-(0 if j==x.shape[2] else x[U,k,j]-x[V,k,j]))
        score=max(1000.,c.costs[0]*float(p.sum())*(c.st[k,TF]+max(c.costs[4],c.costs[6]))+starts)
        items.append([i/24.,(j-i)/24.,np.log1p(p.sum()),np.log1p(uncovered.sum()),
            np.log1p(uncovered.max()),np.log1p(dr.sum()),np.log1p(c.st[k,TF]),
            np.arcsinh(starts/1000.),np.log1p(max(0.,c.st[k,DM]-np.sum(x[DA,k]))),
            np.log1p(c.st[k,DR])])
        missing.append(float(uncovered.sum()))
        dr_available.append(float(dr.sum()))
        scale.append(score)
    F,_=encode(np.array(items),np.array(missing),np.array(dr_available),programmed)
    return F,np.array(scale)

def rollout(c,q,arm,weights,labels=None):
    if arm=="physical" and labels is None:
        z,m,_=rules.combined(c,q,BUDGET)
        return z,m
    rd,rb=s.prepare(c,14),s.prepare(c,4)
    remaining=fwd.menu(c,q)
    z=q
    moves=0
    for step in range(BUDGET):
        # Examine only as many queue entries as needed for lookahead.
        local=[];idx=0
        while idx<len(remaining) and len(local)<4:
            e=remaining[idx]
            if not np.all(z[2][U,e[0],e[1]:e[2]]>.5):
                remaining.pop(idx)
                continue
            local.append(e);idx+=1
        if not local:
            break
        if step<8 and labels is None:
            action=0
        else:
            coverage=s.renewable_cover(z[2],z[4],c.topology)
            F,scale=features(c,z,local,coverage,arm=="programmed_student")
            if labels is not None:
                alternatives=[trial(c,z,e,rd,rb) for e in local]
                returns=np.array([v[1] for v in alternatives])
                dco2=np.array([(z[2][T].sum()-v[0][2][T].sum())*c.costs[0]*
                                THERMAL.emission_rate_t_per_mwh for v in alternatives])
                raw=np.column_stack((returns,np.maximum(0.,dco2)*CARBON_VALUE))
                labels.append((F,np.log1p(raw/scale[:,None]).astype(np.float32)))
                z,g=alternatives[0]
                remaining.pop(0)
                moves+=int(g>0.)
                continue
            if arm=="adaptive_physical":
                thermal=np.expm1(F[:,2].astype(float))
                missing=np.expm1(F[:,3].astype(float))
                dr_match=np.expm1(F[:,-1].astype(float))
                score=scale*np.clip((thermal-missing+dr_match)/np.maximum(.05,thermal),0.,1.)
            else:
                mu,sd,w1,b1,w2,b2=weights
                heads=np.maximum(0.,((F-mu)/sd)@w1.T+b1)@w2.T+b2
                score=np.expm1(np.maximum(0.,heads)).sum(axis=1)*scale
            idx=int(np.argmax(score))
            # Conservative change only on a material predicted advantage.
            action=idx if score[idx]>1.20*score[0]+3000. else 0
        z,g=trial(c,z,remaining.pop(action),rd,rb)
        moves+=int(g>0.)
    return z,moves

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("train","development","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    parser.add_argument("--frozen",type=Path)
    opt=parser.parse_args()
    train,dev=(json.loads(p.read_bytes())["test"] for p in (opt.train,opt.development))
    assert not {r["scenario_id"] for r in train}&{r["scenario_id"] for r in dev}
    cache=opt.out/"labels";cache.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(11041);torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()

    def base(row):
        data,c,q=s.plan(net,recipes,rank,ck,row,"mixed");q,*_=s.apply(c,q,"cover",128)
        return data,c,q

    if opt.frozen:
        with np.load(opt.frozen) as vals:
            weights=tuple(vals[k] for k in ("mu","sd","w1","b1","w2","b2"))
        train_stats=dict(train_rows=None,train_positive=None,checkpoint_frozen=str(opt.frozen))
    else:
        X,Y=[],[]
        for i,row in enumerate(train):
            dst=cache/(row["scenario_id"]+".npz")
            if not dst.exists():
                _,c,q=base(row)
                labels=[];z,_=rollout(c,q,"physical",None,labels)
                ref,_,_=rules.combined(c,q,BUDGET)
                assert abs(z[0]-ref[0])<1.e-4
                f=np.concatenate([x for x,_ in labels]) if labels else np.zeros((0,11),np.float32)
                y=np.concatenate([y for _,y in labels]) if labels else np.zeros((0,2),np.float32)
                tmp=dst.with_suffix(".tmp.npz")
                np.savez_compressed(tmp,x=f,y=y);tmp.replace(dst)
            with np.load(dst) as v:
                X.append(v["x"]);Y.append(v["y"])
            print("train",i+1,len(Y[-1]),int(np.sum(Y[-1][:,0]>0)),flush=True)
        X,Y=torch.from_numpy(np.concatenate(X)).float(),torch.from_numpy(np.concatenate(Y)).float()
        mu,sd=X.mean(0),X.std(0).clamp(min=.1);X=(X-mu)/sd
        model=nn.Sequential(nn.Linear(X.shape[1],24),nn.ReLU(),nn.Linear(24,2))
        optim=torch.optim.AdamW(model.parameters(),lr=.004)
        for _ in range(32):
            for j in torch.randperm(len(Y)).split(128):
                optim.zero_grad()
                pred=model(X[j])
                loss=(nn.functional.smooth_l1_loss(pred,Y[j],reduction="none")*
                      torch.where(Y[j]>0.,2.,1.)).mean()
                loss.backward();optim.step()
        model.eval()
        weights=tuple(w.detach().numpy().astype(np.float64) for w in (mu,sd,*model.parameters()))
        np.savez(opt.out/"checkpoint.npz",mu=weights[0],sd=weights[1],w1=weights[2],b1=weights[3],w2=weights[4],b2=weights[5])
        train_stats=dict(train_rows=len(Y),train_positive=int(torch.sum(Y[:,0]>0)))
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
                t=perf_counter();z,n=rollout(c,q,arm,weights);ts.append(perf_counter()-t)
            assert np.array_equal(z[2][SL],q[2][SL])
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),moves=n,
                          audit=d.audit_physical(data,z,model=builder))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst);rows.append(rec)
        print("dev",i+1,[(a,round(rec[a]["eur"]-rec["physical"]["eur"])) for a in ARMS],flush=True)
    report=dict(n=len(rows),**train_stats,
                max_audit=max(r[a]["audit"] for r in rows for a in ARMS))
    for a,b in (("adaptive_physical","physical"),("student","physical"),("student","adaptive_physical"),("programmed_student","student")):
        report[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r[a][k]-r[b][k] for r in rows])
            report[a+"__"+b][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                       wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
