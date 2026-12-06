"""Complete policy: distil arithmetic plans, then fine-tune on physical outcomes."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn

from .coupled_anticipatory import cycle_states, flex_controls, neutral
from .coupled_grid import (commitment, decode, grid_case, operating_cost, reserve_headroom,
                           slices, validate, widths)
from .coupled_multicycle import ANCHOR, options_plan
from .coupled_network_merit import dispatch_controls, reserve_controls
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid, reference_commands

KEYS=("cost","reserve","backup")
SCALES=np.array([1000.,8.,8.])


def case():
    g=grid()
    return replace(g,zones=2,plants=g.plants[:4],lines=g.lines[:1])


def physical(g,q):
    return np.array([operating_cost(g,q),q.reserve_shortfall.sum(),q.backup.sum()])


def encode(g,x,q,*,verify=True):
    """Inverse of the constructive decoder on attainable actions (no optimizer)."""
    t=x.T
    sl=slices(g,t)
    a=np.full(widths(g,x)[1],.5)
    valid=np.ones_like(a)
    a[sl[1]]=1.
    a=flex_controls(g,x,a,q.soc,q.debt)
    a[sl[4]]=(.5+.5*q.flow/np.asarray([l[2] for l in g.lines])[:,None]).ravel()
    uc=a[sl[0]].reshape(len(g.plants),t)
    mc=valid[sl[0]].reshape(uc.shape)
    for i,pl in enumerate(g.plants):
        nxt=t+100
        upper=np.zeros(t)
        for h in range(t-1,-1,-1):
            if not q.on[i,h]:
                nxt=h
            else:
                upper[h]=min(pl.capacity,(nxt-h)*pl.down)
        prev=0.
        for h in range(t):
            lo=max(0.,prev-pl.down)
            hi=min(upper[h],prev+pl.up)
            if hi-lo>1.e-9:
                uc[i,h]=(q.p[i,h]-lo)/(hi-lo)
            else:
                mc[i,h]=.02
            prev=q.p[i,h]
    cap=reserve_headroom(g,q.on,q.p)
    a[sl[5]]=np.divide(q.reserve,cap,out=np.zeros_like(cap),where=cap>1.e-9).ravel()
    valid[sl[5]]=np.where(cap>1.e-9,1.,.04).ravel()
    free=np.zeros_like(x.demand)
    for i,p in enumerate(g.plants):
        free[p.zone]+=q.reserve[i]
    wire=a[sl[6]].reshape(q.flow.shape)
    for j,(u,v,c) in enumerate(g.lines):
        f=q.reserve_flow[j]
        room=np.minimum(np.where(f>=0,free[u],free[v]),np.maximum(0.,c-np.abs(q.flow[j])))
        wire[j]=.5+.5*np.divide(f,room,out=np.zeros_like(f),where=room>1.e-9)
        free[u]-=np.maximum(f,0)
        free[v]-=np.maximum(-f,0)
    valid[sl[1]]=0.03
    b=q.on.ravel()
    a=np.clip(a,0,1)
    if verify:
        replay=decode(g,x,b,a)
        if not validate(g,x,replay):
            raise AssertionError("inverse invalid")
        for k in ("on","p","soc","debt","flow","reserve","reserve_flow","backup"):
            np.testing.assert_allclose(getattr(replay,k),getattr(q,k),atol=2.e-7,rtol=0.)
    return b,a,valid


def teacher(g,x):
    ctx=neutral(g,x)
    q=options_plan(g,x,ctx,(1,1,1.),fixed_anchor_commitment=True)
    m=physical(g,q)
    return q,m


def bank(g,x,q):
    """One-step offline arithmetic neighbor generation, never called at prediction."""
    src=q.on.copy()
    effective=x.demand+q.charge-q.discharge-q.deferred+q.recovered
    base=physical(g,q)
    yield q,base
    ctx=neutral(g,x)
    for t in ((1,8,1.),(4,4,1.)):
        v=options_plan(g,x,ctx,t,fixed_anchor_commitment=True)
        yield v,physical(g,v)
    for i in range(1,len(g.plants),2):
        peak=(q.p[i]+.2*x.demand[g.plants[i].zone]-x.renewable[g.plants[i].zone])
        for h in np.argsort(peak)[:2]:
            target=src.copy()
            l=max(0,min(h-1,x.T-3)); r=l+3
            target[i,l:r]=0
            target=commitment(g,target)
            if np.array_equal(target,src):
                continue
            ctrl,_=dispatch_controls(g,replace(x,demand=effective),target.ravel(),usable=.90)
            v=reserve_controls(g,x,target.ravel(),flex_controls(g,x,ctrl,q.soc,q.debt))
            yield v,physical(g,v)


def choose_neighbour(g,x,q,m):
    legal=[(v,e) for v,e in bank(g,x,q) if validate(g,x,v) and np.all(e[1:]<=m[1:]+1e-7)]
    return min(legal,key=lambda a:a[1][0])


def features(xs):
    return np.asarray([np.r_[x.demand.ravel(),x.renewable.ravel(),(x.demand-x.renewable).ravel(),
                            x.start_soc] for x in xs],np.float32)


class Network(nn.Module):
    def __init__(self,ni,nb,nc):
        super().__init__()
        self.core=nn.Sequential(nn.Linear(ni,192),nn.GELU(),nn.Linear(192,192),nn.GELU())
        self.b=nn.Linear(192,nb)
        self.c=nn.Linear(192,nc)
        self.nbits=nb
        nn.init.zeros_(self.c.bias)
        nn.init.constant_(self.b.bias,.25)

    def forward(self,x):
        h=self.core(x)
        return self.b(h),self.c(h)+.5

    def plan(self,g,x,f):
        with torch.no_grad():
            b,a=self(f)
        return decode(g,x,(b.numpy()>=0).astype(int),a.numpy().astype(float))


def fit(model,xx,yy,n,seed,lr):
    b,a,w=map(torch.from_numpy,yy)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.005)
    rng=torch.Generator().manual_seed(seed)
    for _ in range(n):
        for ix in torch.randperm(len(xx),generator=rng).split(64):
            pb,pa=model(xx[ix])
            loss=nn.functional.binary_cross_entropy_with_logits(pb,b[ix])+3*((pa-a[ix]).square()*w[ix]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


def targets(g,xx,plans):
    return tuple(np.asarray(z,dtype=np.float32) for z in zip(*[encode(g,x,q) for x,q in zip(xx,plans,strict=True)]))


def mean_plan(g,xs,F,model):
    return np.mean([physical(g,model.plan(g,x,f)) for x,f in zip(xs,F,strict=True)],0)


def analyse(seed,out,ntrain,nval,ntest,epochs):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g=case(); tr,va,te=np.random.SeedSequence(seed).spawn(3)
    train=scenarios(2,8,ntrain,tr,"train")
    val=scenarios(2,8,nval,va,"val")
    test=scenarios(2,8,ntest,te,"test")
    tx=features(train); mu=tx.mean(0); sd=np.maximum(tx.std(0),.5)
    standard=lambda xs:torch.from_numpy((features(xs)-mu)/sd)
    tx=standard(train); vx=standard(val); ex=standard(test)
    raw=[teacher(g,x) for x in train]
    teachers=[q for q,m in raw]
    enhanced=[choose_neighbour(g,x,q,m)[0] for x,(q,m) in zip(train,raw,strict=True)]
    y=targets(g,train,teachers)
    y2=targets(g,train,enhanced)
    vbase=np.mean([teacher(g,x)[1] for x in val],0)
    nb,nc=widths(g,train[0])
    model=Network(tx.shape[1],nb,nc)
    fit(model,tx,y,epochs,seed,.002)
    model.eval()
    import copy
    distill=copy.deepcopy(model)
    best=None
    for steps in (0,15,30,45):
        if steps:
            fit(model,tx,y2,15,seed+steps,.00065)
        val_mean=mean_plan(g,val,vx,model)
        merit=(np.any(val_mean[1:]>vbase[1:]+.01),val_mean[0])
        if best is None or merit<best[0]:
            best=(merit,steps,copy.deepcopy(model),val_mean)
    _,selected,refined,val_mean=best
    planlist={"distill":distill,"refined":refined}
    torch.save(dict(mu=mu,sd=sd,models={k:v.state_dict() for k,v in planlist.items()}),out/"model.pt")
    rows=[]
    for i,x in enumerate(test):
        start=perf_counter_ns()
        b=reference_commands(g,x)
        ctrl=np.full(widths(g,x)[1],.5)
        ctrl[slices(g,x.T)[1]]=1.
        qf=decode(g,x,b,ctrl,residual=True)
        time_fast=(perf_counter_ns()-start)/1.e6
        if not validate(g,x,qf):
            raise AssertionError("fast rule plan invalid")
        start=perf_counter_ns()
        q,m=teacher(g,x)
        time_rule=(perf_counter_ns()-start)/1.e6
        start=perf_counter_ns()
        qh,mh=choose_neighbour(g,x,q,m)
        time_search=(perf_counter_ns()-start)/1.e6+time_rule
        entry=dict(id=x.id,fast_rule=physical(g,qf).tolist(),fast_rule_ms=time_fast,fast_rule_peaker=int(qf.on[1::2].sum()),
                   rule=m.tolist(),rule_search=mh.tolist(),rule_ms=time_rule,rule_search_ms=time_search,
                   rule_peaker=int(q.on[1::2].sum()),rule_search_peaker=int(qh.on[1::2].sum()))
        for name,p in planlist.items():
            start=perf_counter_ns()
            qq=p.plan(g,x,standard([x])[0])
            entry[name+"_ms"]=(perf_counter_ns()-start)/1.e6
            if not validate(g,x,qq):
                raise AssertionError("full direct plan invalid")
            entry[name]=physical(g,qq).tolist()
            entry[name+"_peaker"]=int(qq.on[1::2].sum())
            entry[name+"_peaker_match"]=float((qq.on[1::2]==q.on[1::2]).mean())
            entry[name+"_battery"]=float(qq.charge.sum())
        rows.append(entry)
    keys=("fast_rule","rule","rule_search","distill","refined")
    result=dict(seed=seed,ntrain=ntrain,nval=nval,ntest=ntest,selected_steps=selected,
                val_mean=val_mean.tolist(),teacher_mean=vbase.tolist(),
                n_train_cost_better=sum(operating_cost(g,a)<operating_cost(g,b)-1.e-7 for a,b in zip(enhanced,teachers)),
                means={k:dict(zip(KEYS,np.mean([r[k] for r in rows],0).tolist())) for k in keys},
                times_ms={k:np.quantile([r[k+"_ms"] for r in rows],[.5,.95]).tolist() for k in keys},
                peaker_range={k:[min(r[k+"_peaker"] for r in rows),max(r[k+"_peaker"] for r in rows)] for k in keys},
                mean_peaker_match={k:float(np.mean([r[k+"_peaker_match"] for r in rows])) for k in planlist},
                all_passed=True,rows=rows)
    (out/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="rows"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--train",type=int,default=256)
    p.add_argument("--val",type=int,default=64)
    p.add_argument("--test",type=int,default=80)
    p.add_argument("--epochs",type=int,default=100)
    a=p.parse_args()
    analyse(a.seed,a.out,a.train,a.val,a.test,a.epochs)

