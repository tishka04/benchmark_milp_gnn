"""Direct residual outputs on top of a full-forecast deterministic schedule."""
import argparse
import json
from pathlib import Path

import numpy as np

from .coupled_anticipatory import KEYS, neutral, scheduled, invert
from .coupled_grid import centered, slices, validate
from .coupled_network_merit import reserve_controls
from .coupled_physical_pilot import action_bank
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid, metrics
from .joint_learning import Contract, Policy, initialize, realize

# Fixed from two completed, disjoint introductory portfolios. No test tuning.
ANCHOR=(1.,1.,1,.90)


def prepare(g,x):
    bits,a,q=scheduled(g,x,neutral(g,x),ANCHOR,with_controls=True)
    return bits,a,q


def plan(g,x,ctx,u,raw):
    bits,a,_=ctx
    y=centered(0.,1.,a,np.clip(raw,0.,1.))
    # Keep one shared, arithmetic physical reserve rule.
    si=slices(g,x.T)
    y[si[5]]=a[si[5]]
    y[si[6]]=a[si[6]]
    return reserve_controls(g,x,bits^u,y)


def values(g,x,q):
    m=metrics(g,x,q)
    return np.array([m[k] for k in KEYS])


def feasible_change(new,old):
    return new[0]<old[0]-1. and np.all(new[1:3]<=old[1:3]+1e-7)


def train_update(g,model,x,hood,emb,base,rng,budget):
    h=emb[x.id]
    u,raw=model.action(h)
    b,a,_=base[x.id]
    current=plan(g,x,base[x.id],u,raw)
    c=values(g,x,current)
    active=centered(0.,1.,a,np.clip(raw,0.,1.))
    bank,_=action_bank(g,x,b,u,active,rng,current,budget)
    ranked=[]
    for _,(v,y,kind) in bank:
        new=invert(0.,1.,a,y)
        trial=plan(g,x,base[x.id],v,new)
        m=values(g,x,trial)
        if feasible_change(m,c):
            ranked.append((m[0],v,new,kind))
    ranked.sort(key=lambda t:t[0])
    def score(p,s):
        return values(g,s,plan(g,s,base[s.id],*p.action(emb[s.id])))
    prior=np.stack([score(model,s) for s in hood])
    viable=[]
    for v,new,y,kind in ranked[:5]:
        p,_=realize(model,h,u,raw,Contract(x.id,new,y,c[0]-v,v,kind))
        source=plan(g,x,base[x.id],*p.action(h))
        if abs(values(g,x,source)[0]-v)>1e-5 or not validate(g,x,source):
            raise RuntimeError("Bad learned schedule")
        diff=np.stack([score(p,s) for s in hood])-prior
        if sum(diff[:,0]<-1.)>=3 and np.mean(diff[:,0])<-1. and np.all(np.mean(diff[:,1:3],0)<=1e-7):
            viable.append((float(np.mean(diff[:,0])),p,kind))
    if not viable:
        return model,"none"
    _,p,k=min(viable,key=lambda row:row[0])
    return p,k


def run(out,seed,train_n,val_n,test_n,epochs,budget):
    out.mkdir(parents=True,exist_ok=False)
    g=grid()
    tr,va,te=np.random.SeedSequence(seed).spawn(3)
    train=scenarios(3,24,train_n,tr,"train")
    val=scenarios(3,24,val_n,va,"val")
    test=scenarios(3,24,test_n,te,"test")
    all_days=(*train,*val,*test)
    prep={x.id:prepare(g,x) for x in all_days}
    features={x.id:np.r_[x.features(),prep[x.id][2].backup.ravel(),prep[x.id][2].reserve_shortfall.ravel()]
              for x in all_days}
    X=np.stack([features[x.id] for x in train])
    mu=X.mean(0)
    std=np.maximum(X.std(0),.1)
    z={x.id:(features[x.id]-mu)/std for x in all_days}
    near={x.id:sorted([s for s in train if s.id!=x.id],
                      key=lambda s:float(np.sum((z[x.id]-z[s.id])**2)))[:5] for x in train}
    b,a,q=prep[train[0].id]
    net=initialize(721,len(mu),len(b),len(a),width=64)
    bb=.025*net.binary
    bb[:,-1]=-.45
    aa=np.zeros_like(net.continuous)
    aa[:,-1]=.5
    p=Policy(net.representation,bb,aa)
    em={x.id:p.embedding(z[x.id]) for x in all_days}
    counts={}
    def ref(x):
        return values(g,x,prep[x.id][2])
    def predict(p,x):
        q=plan(g,x,prep[x.id],*p.action(em[x.id]))
        if not validate(g,x,q):
            raise RuntimeError("Bad output")
        return values(g,x,q)
    if not np.allclose(predict(p,train[0]),ref(train[0]),atol=1e-7):
        raise RuntimeError("Nonneutral direct learner")
    checkpoints=[p]
    for e in range(epochs):
        order=np.random.default_rng(seed+e*131).permutation(train_n)
        for k,j in enumerate(order):
            x=train[j]
            rng=np.random.default_rng(np.random.SeedSequence([seed,672,e,k]))
            p,kind=train_update(g,p,x,near[x.id],em,prep,rng,budget)
            counts[kind]=counts.get(kind,0)+1
        checkpoints.append(p)
        print(json.dumps(dict(seed=seed,epoch=e+1,counts=counts)),flush=True)
    anchor_val=np.stack([ref(x) for x in val])
    val_deltas=np.stack([(np.stack([predict(w,x) for x in val])-anchor_val).mean(0) for w in checkpoints])
    admiss=np.all(val_deltas[:,1:3]<=1e-7,1)
    best=int(np.argmin(np.where(admiss,val_deltas[:,0],np.inf)))
    arms=dict(anticipatory=np.stack([ref(x) for x in test]),
              direct_selected=np.stack([predict(checkpoints[best],x) for x in test]),
              direct_last=np.stack([predict(checkpoints[-1],x) for x in test]))
    record=dict(seed=seed,train=train_n,val=val_n,test=test_n,epochs=epochs,budget=budget,
                selected_epoch=best,validation_deltas=val_deltas.tolist(),updates=counts,
                means={n:dict(zip(KEYS,np.mean(rows,0).tolist())) for n,rows in arms.items()},
                days=[dict(id=x.id,**{n:dict(zip(KEYS,rows[j].tolist()))
                      for n,rows in arms.items()}) for j,x in enumerate(test)])
    (out/"summary.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in record.items() if k!="days"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--train",type=int,default=56)
    p.add_argument("--val",type=int,default=24)
    p.add_argument("--test",type=int,default=40)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--budget",type=int,default=36)
    a=p.parse_args()
    run(a.out,a.seed,a.train,a.val,a.test,a.epochs,a.budget)

