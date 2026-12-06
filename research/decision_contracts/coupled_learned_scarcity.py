"""Learn a day-ahead scarcity correction, without learning unit on/off."""
import argparse
import json
from pathlib import Path

import numpy as np

from .coupled_anticipatory import neutral, scheduled
from .coupled_grid import line_imports
from .coupled_multicycle import ANCHOR, options_plan
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid, metrics

# These fixed candidates were evaluated on earlier, disjoint portfolios.
OPTIONS=((1,1,1.),(4,1,1.),(1,8,1.),(2,8,1.),(4,8,1.))
KEYS=("cost","reserve","backup","battery","demand_response","commitment","flow")


def features(g,x,ctx):
    q,p=ctx[2:4]
    t=x.T
    z=g.zones
    expand=lambda v:np.broadcast_to(v,(z,t))
    net=x.demand-x.renewable
    nimp=line_imports(g,q.flow,t)
    future=np.maximum.reduce([net,np.c_[net[:,1:],net[:,-1]],np.c_[net[:,2:],net[:,-1],net[:,-1]]])
    values=(p/180.,net/65.,(net-net.mean(1,keepdims=True))/28.,
            (net-net.mean(0,keepdims=True))/35.,(future-net)/18.,
            q.backup/10.,q.reserve_shortfall/7.,nimp/20.,
            expand(x.start_soc[:,None]/30.),expand(np.sin(2*np.pi*np.arange(t)/t)),
            expand(np.cos(2*np.pi*np.arange(t)/t)),expand(np.arange(z)[:,None]/max(1,z-1)))
    return np.stack(values,axis=-1)


def pack(g,x,proj):
    ctx=neutral(g,x)
    b,_,_=scheduled(g,x,ctx,ANCHOR,with_controls=True)
    F=features(g,x,ctx)
    H=np.concatenate((F,np.tanh(F@proj),np.ones((*F.shape[:2],1))),axis=-1)
    return x,ctx,b,H


def assess(g,tup,opt,w=None):
    x,ctx,b,H=tup
    p=None if w is None or not np.any(w) else np.clip(ctx[3]+35.*np.tanh(H@w),0.,450.)
    q=options_plan(g,x,ctx,opt,fixed_anchor_commitment=True,prices_override=p)
    if not np.array_equal(q.on.ravel(),b):
        # The reference carries the legal latch; raw commands can differ.
        from .coupled_grid import commitment
        if not np.array_equal(q.on,commitment(g,b.reshape(q.on.shape))):
            raise RuntimeError("The learned scarcity signal changed commitment")
    m=metrics(g,x,q)
    return np.array([m[k] for k in KEYS])


def verified(anchor, proposal):
    """Choose one of two explicit schedules, never degrade either service total."""
    keep=(proposal[:,0]<anchor[:,0]-1.e-7)&np.all(proposal[:,1:3]<=anchor[:,1:3]+1.e-8,axis=1)
    return np.where(keep[:,None],proposal,anchor)


def run(seed,out,ntrain,nval,ntest,steps):
    out.mkdir(parents=True,exist_ok=False)
    g=grid()
    tr,va,te=np.random.SeedSequence(seed).spawn(3)
    rng=np.random.default_rng(seed+93)
    proj=np.random.default_rng(5507).normal(0.,.55,(12,10))
    train=[pack(g,x,proj) for x in scenarios(3,24,ntrain,tr,"train")]
    val=[pack(g,x,proj) for x in scenarios(3,24,nval,va,"val")]
    test=[pack(g,x,proj) for x in scenarios(3,24,ntest,te,"test")]
    scores=np.array([[assess(g,t,k) for k in OPTIONS] for t in train])
    mean=scores.mean(0)
    guard=(mean[:,1]<=mean[0,1]+1e-8)&(mean[:,2]<=mean[0,2]+1e-8)
    best=int(np.argmin(np.where(guard,mean[:,0],np.inf)))
    # Learn from a baseline that already schedules multiple cycles whenever
    # supported by training service metrics, or preserve the stronger anchor.
    opt=OPTIONS[best]
    train_base=scores[:,best,:]
    w=np.zeros(train[0][3].shape[-1])
    checkpoints=[w.copy()]
    history=[]
    # Derivative-free antithetic directions. Objective is in EUR/day and
    # includes penalties for scenario-wise degradation relative to the rule.
    def loss(w,idx):
        y=np.stack([assess(g,train[j],opt,w) for j in idx])-train_base[idx]
        return float(np.mean(y[:,0]+500.*np.maximum(y[:,1],0.)+350.*np.maximum(y[:,2],0.))
                     +15.*(w@w))
    for k in range(steps):
        idx=rng.choice(len(train),size=6,replace=False)
        D=rng.normal(size=(6,w.size))
        D/=np.linalg.norm(D,axis=1)[:,None]
        sigma=.32 if k<steps//2 else .16
        changes=np.array([loss(w+sigma*d,idx)-loss(w-sigma*d,idx) for d in D])
        direction=changes@D
        norm=np.linalg.norm(direction)
        if norm>1e-10:
            candidate=w-.16*direction/norm
            if loss(candidate,idx)<loss(w,idx):
                w=candidate
        if k+1 in (steps//3,2*steps//3,steps):
            checkpoints.append(w.copy())
            history.append({"step":k+1,"weight_norm":float(np.linalg.norm(w))})
            print(json.dumps(history[-1]),flush=True)
    val_samples=np.stack([np.stack([assess(g,t,opt,p) for t in val]) for p in checkpoints])
    vd=(val_samples-val_samples[:1]).mean(1)
    acceptable=np.all(vd[:,1:3]<=1e-8,axis=1)
    idx=int(np.argmin(np.where(acceptable,vd[:,0],np.inf)))
    fixed_pair=int(np.argmin([verified(train_base,scores[:,k,:])[:,0].mean() for k in range(len(OPTIONS))]))
    verified_checkpoints=np.stack([verified(val_samples[0],p) for p in val_samples])
    checked_idx=int(np.argmin(verified_checkpoints[:,:,0].mean(1)))
    test_arms={
        "one_cycle":np.stack([assess(g,t,OPTIONS[0]) for t in test]),
        "best_rule":np.stack([assess(g,t,opt) for t in test]),
        "learned":np.stack([assess(g,t,opt,checkpoints[idx]) for t in test]),
        "learned_last":np.stack([assess(g,t,opt,checkpoints[-1]) for t in test])
    }
    test_arms["fixed_verified"]=verified(test_arms["best_rule"],
                          np.stack([assess(g,t,OPTIONS[fixed_pair]) for t in test]))
    test_arms["learned_verified"]=verified(test_arms["best_rule"],
                          np.stack([assess(g,t,opt,checkpoints[checked_idx]) for t in test]))
    outp=dict(seed=seed,n=ntest,training_days=ntrain,validation_days=nval,steps=steps,
              fixed_pair=OPTIONS[fixed_pair],selected_verified_checkpoint=checked_idx,
              selected_rule=opt,selected_checkpoint=idx,validation_deltas=vd.tolist(),history=history,
              means={k:dict(zip(KEYS,x.mean(0).tolist())) for k,x in test_arms.items()},
              days=[dict(id=t[0].id,**{k:dict(zip(KEYS,v[j].tolist())) for k,v in test_arms.items()})
                    for j,t in enumerate(test)])
    (out/"summary.json").write_text(json.dumps(outp,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in outp.items() if k!="days"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--train",type=int,default=56)
    p.add_argument("--val",type=int,default=24)
    p.add_argument("--test",type=int,default=40)
    p.add_argument("--steps",type=int,default=24)
    a=p.parse_args()
    run(a.seed,a.out,a.train,a.val,a.test,a.steps)

