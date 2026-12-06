"""Distill a conservative gate for reverse storage, against an exact screen."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
import torch
from torch import nn

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_bridge_reverse as rev
from . import benchmark_native_shutdown_storage_bridge as fwd
from .benchmark_native_commit_route import room_path
from .benchmark_native_decoder import SL,U,Q,PQ,B,C,P,PD,BP,PP,WW,SW,O

ARMS=("ungated","screen","student","student_programmed")
EPS=fwd.EPS

@njit(cache=True)
def score_features(x,f,st,par,rr,ix,program):
    total,max_need,holes,cap_sum,short,late_spill=0.,0.,0,0.,0.,0.
    H=x.shape[2]
    targets=np.argwhere(x[SL]>1.e-8)
    for it in range(len(targets)):
        k,h=targets[it,0],targets[it,1]
        need=x[SL,k,h]
        if need<.05 or h==H-1:
            return False,np.zeros(7)
        available=0.; fixed_power_bound=0.
        for r in ix[k]:
            if r<0:
                break
            route=rr[r];z=int(route[0,0])
            room=max(0.,room_path(f,route,h))
            head=0.
            if x[C,z,h]<=1.e-9:
                a=max(0.,st[z,BP]-x[B,z,h])
                b=max(0.,x[Q,z,h])*par[8]/par[0]
                head+=(max(0.,a-max(0.,a-b)) if program else min(a,b))
            if x[P,z,h]<=1.e-9:
                a=max(0.,st[z,PP]-x[PD,z,h])
                b=max(0.,x[PQ,z,h])*par[10]/par[0]
                head+=(max(0.,a-max(0.,a-b)) if program else min(a,b))
            available+=min(head,room)
            fixed_power_bound+=head
        # Routes can gain headroom after an opposing transfer. Use
        # only capacity and stored energy for this impossibility bound.
        if fixed_power_bound < need-1.e-7:
            return False,np.zeros(7)
        total+=need
        max_need=max(max_need,need)
        holes+=1
        cap_sum+=available
        short+=h/H
        # Coarse proxy only: the exact transaction enforces later line limits.
        late_spill+=x[O,k,h+1:].sum()+x[WW,k,h+1:].sum()+x[SW,k,h+1:].sum()
    return True,np.array([np.log1p(total),np.log1p(max_need),holes,
            np.log1p(cap_sum),np.log1p(max(0.,cap_sum-total)),
            short/max(1.,holes),np.log1p(late_spill)])

def execute(c,baseline,arm,weights,cap,labels=None):
    direct,short=s.prepare(c,14),s.prepare(c,4)
    z=baseline
    moves=0; calls=0; offered=0; reverse=0; checks=0
    for k,a,b in fwd.menu(c,baseline):
        if checks>=cap:
            break
        if not np.all(z[2][U,k,a:b]>.5):
            continue
        checks+=1
        ok,x,f,g,need=fwd.direct_prefix(z[2],z[4],c.st,c.costs,*direct,k,a,b)
        if not ok:
            continue
        n=0
        if need>EPS:
            x,f,h,_=fwd.bridge4(x,f,c.st,c.costs,*short,True,x[SL]>EPS)
            if np.max(x[SL])>EPS:
                offered+=1
                possible,F=True,None
                if arm!="ungated" or labels is not None:
                    possible,F=score_features(x,f,c.st,c.costs,*short,arm=="student_programmed")
                if arm!="ungated" and not possible:
                    continue
                if arm.startswith("student"):
                    mu,sd,w1,b1,w2,b2,threshold=weights
                    score=(w2@np.maximum(0.,w1@((F-mu)/sd)+b1)+b2)[0]
                    if score<threshold:
                        continue
                calls+=1
                x,f,j,n=rev.recharge_later(x,f,c.st,c.costs,*short)
                h+=j
                accepted=(np.max(x[SL])<=EPS and
                          g+h-c.costs[3]*(need-x[SL].sum())*c.costs[0]>EPS)
                if labels is not None:
                    if accepted and not possible:
                        raise AssertionError("Necessary screen rejected successful reverse trial")
                    if possible:
                        labels.append((F,int(accepted)))
                if not accepted:
                    continue
            g+=h-c.costs[3]*(need-x[SL].sum())*c.costs[0]
        if g<=EPS:
            continue
        x[SL]=z[2][SL]
        if not (np.array_equal(x[Q,:,-1],z[2][Q,:,-1]) and
                np.array_equal(x[PQ,:,-1],z[2][PQ,:,-1])):
            raise AssertionError("Terminal SOC changed")
        z=(z[0]-g,z[1],x,z[3],f,z[5])
        reverse+=int(n>0)
        moves+=1
    return z,dict(moves=moves,reverse=reverse,offered=offered,calls=calls,checks=checks)

def learn(X,Y,dest):
    X=torch.from_numpy(np.concatenate(X)).float()
    Y=torch.from_numpy(np.concatenate(Y)).float()
    if not len(Y) or torch.all(Y==Y[0]):
        raise ValueError("Both successful and refused sequential targets are required")
    mu,sd=X.mean(0),X.std(0).clamp(min=.1)
    X=(X-mu)/sd
    model=nn.Sequential(nn.Linear(X.shape[1],16),nn.ReLU(),nn.Linear(16,1))
    optim=torch.optim.AdamW(model.parameters(),lr=.004)
    for _ in range(60):
        for j in torch.randperm(len(Y)).split(128):
            optim.zero_grad()
            logits=model(X[j]).flatten()
            loss=nn.functional.binary_cross_entropy_with_logits(
                logits,Y[j],weight=torch.where(Y[j]>.5,2.,1.))
            loss.backward()
            optim.step()
    model.eval()
    with torch.inference_mode():
        # Conservative train-only threshold: preserve all successful targets.
        logits=model(X).flatten()
        threshold=float(logits[Y==1].min())-.05
        skipped=int((logits<threshold).sum())
        w=tuple(t.detach().numpy().astype(np.float64) for t in (mu,sd,*model.parameters()))
    np.savez(dest,mu=w[0],sd=w[1],w1=w[2],b1=w[3],w2=w[4],b2=w[5],threshold=threshold)
    return (*w,threshold),dict(train_rows=len(Y),train_positive=int(Y.sum()),train_skipped=skipped)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("train","development","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    opt=parser.parse_args()
    train,dev=(json.loads(p.read_bytes())["test"] for p in (opt.train,opt.development))
    assert not {r["scenario_id"] for r in train} & {r["scenario_id"] for r in dev}
    cache=opt.out/"labels"
    cache.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(220712)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()

    def base(row):
        data,c,q=s.plan(net,recipes,rank,ck,row,"mixed")
        q,*_=s.apply(c,q,"cover",128)
        return data,c,q

    X,Y=[],[]
    for i,row in enumerate(train):
        dst=cache/(row["scenario_id"]+".npz")
        if not dst.exists():
            _,c,q=base(row)
            labels=[]
            execute(c,q,"ungated",None,32,labels)
            tmp=dst.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,x=np.array([v[0] for v in labels]).reshape(-1,7),
                                y=np.array([v[1] for v in labels],dtype=np.float32))
            tmp.replace(dst)
        with np.load(dst) as vals:
            X.append(vals["x"]);Y.append(vals["y"])
        print("train",i+1,len(Y[-1]),int(Y[-1].sum()),flush=True)
    model,report=learn(X,Y,opt.out/"gate.npz")
    rows=[]
    for i,row in enumerate(dev):
        dst=opt.out/(row["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=base(row)
        builder=d.build_uc_model(data)
        rec=dict(row)
        k=i%len(ARMS)
        for arm in ARMS[k:]+ARMS[:k]:
            ts=[]
            for _ in range(4):
                t=perf_counter()
                z,counters=execute(c,q,arm,model,32)
                ts.append(perf_counter()-t)
            assert np.array_equal(z[2][SL],q[2][SL])
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),
                          audit=d.audit_physical(data,z,model=builder),**counters)
        for k in ("eur","ens","direct_co2_t"):
            assert abs(rec["screen"][k]-rec["ungated"][k])<1.e-5
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        rows.append(rec)
        print("dev",i+1,[(a,rec[a]["calls"],round(rec[a]["eur"]-rec["ungated"]["eur"]))
                           for a in ARMS],flush=True)
    report.update(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ARMS))
    for a,b in (("screen","ungated"),("student","screen"),("student_programmed","student")):
        report[a+"__"+b]={}
        for key in ("eur","ens","direct_co2_t","seconds","calls"):
            z=np.array([r[a][key]-r[b][key] for r in rows])
            report[a+"__"+b][key]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                       wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
