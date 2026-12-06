"""Matched solver-free residual learning over an arithmetic merit-order baseline."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np

from .coupled_grid import Plant,decode,grid_case,slices,widths,validate,operating_cost
from .coupled_pilot import scenarios
from .joint_contrast import matched_pool
from .joint_learning import Contract,Policy,initialize,realize


def grid(strong=True):
    base=grid_case(3,strong)
    plants=tuple(q for z in range(base.zones) for q in (
        Plant(z,46.,9. if strong else 16.,10.,28.+15*z,35.,240.+50*z,3),
        Plant(z,35.,21.,19.,104.+12*z,100.,380.+50*z,3),
    ))
    return replace(base,plants=plants)


def reference_commands(g,x):
    bits=np.zeros((len(g.plants),x.T),dtype=int)
    for i in range(0,len(g.plants),2):
        u=g.plants[i]
        need=np.maximum(0.,x.demand[u.zone]-x.renewable[u.zone])+g.reserve_fraction*x.demand[u.zone]
        reach=np.minimum(u.capacity,u.up*np.arange(1,x.T+1))
        shortage=need>reach
        bits[i]=1
        bits[i+1]=shortage|np.r_[shortage[1:],False]
    return bits.ravel()


def evaluate(g,x,base,u,a):
    return decode(g,x,np.bitwise_xor(base,u),a,residual=True)


def proposals(g,x,base,u,a,rng,q):
    a=np.clip(a,0.,1.)
    t=x.T
    sl=slices(g,t)
    singles=[]
    for i in rng.permutation(len(u))[:18]:
        v=u.copy()
        v[i]^=1
        singles.append((v,a,"bit"))
    for j in rng.permutation(len(a))[:38]:
        y=a.copy()
        y[j]=rng.choice((0.,.2,.5,.8,1.))
        singles.append((u,y,"quantity"))
    deficit=q.backup+q.reserve_shortfall
    net=x.demand-x.renewable
    score=deficit+np.maximum(0.,np.diff(net,axis=1,prepend=net[:,:1]))
    groups=[]
    for cell in np.argsort(-score.ravel())[:12]:
        z,h=divmod(int(cell),t)
        if h>0:
            pre=max(0,h-2)
            y=a.copy()
            y[sl[2].start+z*t+pre]=.95
            y[sl[2].start+z*t+h]=.05
            groups.append((u,y,"storage_shift"))
            y=y.copy()
            y[(2*z)*t+pre]=.92
            groups.append((u,y,"thermal_storage"))
        if h<t-1:
            y=a.copy()
            y[sl[3].start+z*t+h]=.95
            y[sl[3].start+z*t+min(h+2,t-1)]=.08
            groups.append((u,y,"demand_recovery"))
        b=(2*z+1)*t+max(0,h-1)
        v=u.copy()
        v[b]=1-base[b]
        y=a.copy()
        y[sl[5].start+(2*z+1)*t+h]=.85
        groups.append((v,y,"peaker_reserve"))
        for j,(src,dst,_) in enumerate(g.lines):
            if z not in (src,dst):
                continue
            other=src if z==dst else dst
            if net[other,h]>=net[z,h]:
                continue
            y=a.copy()
            y[sl[4].start+j*t+h]=.78 if z==dst else .22
            y[sl[6].start+j*t+h]=.72 if z==dst else .28
            groups.append((u,y,"energy_reserve_transfer"))
    return [singles[k] for k in rng.permutation(len(singles))]+[groups[k] for k in rng.permutation(len(groups))]


def step(g,pol,x,z,base,neighbors,rng,mode,budget,pool_factory=None):
    h=pol.embedding(z[x.id])
    u,a=pol.action(h)
    initial=evaluate(g,x,base[x.id],u,a)
    c0=operating_cost(g,initial)
    pool,groups=(matched_pool(proposals(g,x,base[x.id],u,a,rng,initial),u,a,budget)
                 if pool_factory is None else pool_factory(g,x,base[x.id],u,a,rng,initial,budget))
    ranked=[]
    for k,(v,y,kind) in pool:
        q=evaluate(g,x,base[x.id],v,y)
        c=operating_cost(g,q)
        if c0-c>=max(1.,.0004*c0) and not (mode=="masked" and k in groups):
            ranked.append((c,v,y,kind,k in groups))
    ranked.sort(key=lambda r:r[0])
    def value(p,s):
        return operating_cost(g,evaluate(g,s,base[s.id],*p.action(p.embedding(z[s.id]))))
    before=[value(pol,s) for s in neighbors]
    viable=[]
    # Score the same number of support plans in both arms (pad with current policy).
    for j in range(4):
        if j>=len(ranked):
            for s in neighbors:
                value(pol,s)
            continue
        c,v,y,kind,joint=ranked[j]
        p,_=realize(pol,h,u,a,Contract(x.id,v,y,c0-c,c,kind))
        q=evaluate(g,x,base[x.id],*p.action(h))
        if not validate(g,x,q) or abs(operating_cost(g,q)-c)>1e-5:
            raise RuntimeError("Bad learned source")
        gains=[b-value(p,s) for b,s in zip(before,neighbors,strict=True)]
        if sum(d>=1. for d in gains)>len(gains)//2 and mean(gains)>0.:
            viable.append((mean(gains),c0-c,p,joint,kind))
    if not viable:
        return pol,"none",False,len(pool)
    _,_,p,joint,kind=max(viable,key=lambda row:row[:2])
    return p,kind,joint,len(pool)


def metrics(g,x,q):
    return dict(cost=operating_cost(g,q),backup=float(q.backup.sum()),
                reserve=float(q.reserve_shortfall.sum()),battery=float(q.charge.sum()),
                commitment=float(q.on[1::2].sum()),flow=float(np.abs(q.flow).sum()),
                demand_response=float(q.deferred.sum()))


def run(out,seed,train_n,test_n,starts,epochs,budget,strong,*,pool_factory=None):
    out.mkdir(parents=True,exist_ok=False)
    g=grid(strong)
    tr,te=np.random.SeedSequence(seed).spawn(2)
    train=scenarios(3,24,train_n,tr,"train")
    test=scenarios(3,24,test_n,te,"test")
    X=np.stack([q.features() for q in train])
    mu,std=X.mean(0),X.std(0)
    z={q.id:(q.features()-mu)/np.where(std>1e-9,std,1.) for q in (*train,*test)}
    base={q.id:reference_commands(g,q) for q in (*train,*test)}
    nb={s.id:sorted([x for x in train if x.id!=s.id],
                    key=lambda x:float(np.sum((z[x.id]-z[s.id])**2)))[:5] for s in train}
    n,m=widths(g,train[0])
    results=[]
    for i in range(starts):
        model=initialize(601+i,len(mu),n,m)
        bi=model.binary*.05
        bi[:,-1]=-.30
        w=np.zeros_like(model.continuous)
        w[:,-1]=.5
        w[slices(g,test[0].T)[1],-1]=1.
        init=Policy(model.representation,bi,w)
        arms={}
        for mode in ("merit","masked","mixed"):
            p=init
            kinds={}
            evals=0
            samples=[]
            if mode!="merit":
                for e in range(epochs):
                    order=np.random.default_rng(np.random.SeedSequence([seed,801,e,i])).permutation(train_n)
                    for j,k in enumerate(order):
                        s=train[k]
                        rng=np.random.default_rng(np.random.SeedSequence([seed,501,e,i,j]))
                        p,kind,group,count=step(g,p,s,z,base,nb[s.id],rng,mode,budget,pool_factory)
                        kinds[kind]=kinds.get(kind,0)+1
                        if group:
                            kinds["group"]=kinds.get("group",0)+1
                        evals+=count
                        if count!=budget:
                            raise RuntimeError("Candidate budget did not match")
            for x in test:
                u,a=p.action(p.embedding(z[x.id]))
                if mode=="merit" and (np.any(u) or np.any(a!=w[:,-1])):
                    raise RuntimeError("Merit baseline not neutral")
                q=evaluate(g,x,base[x.id],u,a)
                if not validate(g,x,q):
                    raise RuntimeError("Invalid held-out output")
                samples.append(dict(id=x.id,**metrics(g,x,q)))
            arms[mode]=dict(means={k:mean(r[k] for r in samples) for k in samples[0] if k!="id"},
                            days=samples,updates=kinds,candidate_evaluations=evals)
            print(json.dumps(dict(start=i,mode=mode,**arms[mode]["means"],updates=kinds)),flush=True)
        results.append(arms)
        (out/"summary.json").write_text(json.dumps(dict(seed=seed,strong=strong,train=train_n,test=test_n,starts=starts,
            epochs=epochs,budget=budget,runs=results),indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--train",type=int,default=24)
    p.add_argument("--test",type=int,default=32)
    p.add_argument("--starts",type=int,default=2)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--budget",type=int,default=32)
    p.add_argument("--loose",action="store_true")
    a=p.parse_args()
    run(a.out,a.seed,a.train,a.test,a.starts,a.epochs,a.budget,not a.loose)
