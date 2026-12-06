"""Learn hourly headroom for energy vs reserve; all starts/flex fixed."""
import argparse
import json
from pathlib import Path

import numpy as np

from .coupled_anticipatory import neutral
from .coupled_grid import slices, validate
from .coupled_learned_scarcity import KEYS, verified
from .coupled_multicycle import options_plan
from .coupled_network_merit import dispatch_controls, reserve_controls
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid, metrics
from dataclasses import replace

OPT=(1,8,1.)
# Fixed siblings span both constant and state-dependent headroom.
CONFIGS=((-.08,0.,0.),(.08,0.,0.),(.10,0.,0.),
         (0.,.05,0.),(0.,.10,0.),(.05,.13,0.),
         (0.,.10,.06),(.02,.10,.10),(-.03,.05,.06))


def prep(g,x,proj):
    q=options_plan(g,x,neutral(g,x),OPT,fixed_anchor_commitment=True)
    net=x.demand+q.charge-q.discharge-q.deferred+q.recovered
    d=net-x.renewable
    feats=[]
    for e,(i,j,c) in enumerate(g.lines):
        risk=np.maximum(q.reserve_shortfall[i],q.reserve_shortfall[j])/6.
        short=np.maximum(q.backup[i],q.backup[j])/12.
        f=q.flow[e]/c
        feats.append(np.c_[risk,short,np.abs(d[i]-d[j])/40.,f,np.abs(f),
                           np.r_[risk[1:],risk[-1]],np.r_[short[1:],short[-1]],
                           .5*(d[i]+d[j])/65.,q.reserve_flow[e]/c])
    F=np.array(feats)
    E=np.concatenate((F,np.tanh(F@proj),np.ones((*F.shape[:2],1))),axis=-1)
    return x,q,net,F,E


def evaluate(g,tup,w=None,coef=None):
    x,q,net,F,E=tup
    if w is None and coef is None or (w is not None and not np.any(w)):
        p=q
    else:
        if w is not None:
            curve=.90+.10*np.tanh(E@w)
        else:
            c,r,e=coef
            curve=np.clip(.90+c-r*np.minimum(F[:,:,0],2.)+e*np.minimum(F[:,:,1],2.),.80,1.)
        # Only the network cap changes. Re-encode the exact same battery SOC
        # and demand-debt trajectories and reconstruct delivered reserve.
        a,_=dispatch_controls(g,replace(x,demand=net),q.on.ravel(),usable=curve)
        from .coupled_anticipatory import flex_controls
        p=reserve_controls(g,x,q.on.ravel(),flex_controls(g,x,a,q.soc,q.debt))
        if (not validate(g,x,p) or not np.array_equal(p.on,q.on)
                or not np.allclose(p.soc,q.soc) or not np.allclose(p.debt,q.debt)):
            raise RuntimeError("The energy cap altered a fixed physical schedule")
    m=metrics(g,x,p)
    return np.array([m[k] for k in KEYS])


def transfer_grid(zones):
    g=grid()
    plants=tuple(replace(g.plants[i],zone=z,fuel=g.plants[i].fuel+(15.+i*3)*z,
                         startup=g.plants[i].startup+50.*z)
                 for z in range(zones) for i in (0,1))
    lines=tuple((z,z+1,float((11,19,14,24,16,21)[z%6])) for z in range(zones-1))
    return replace(g,zones=zones,plants=plants,lines=lines)


def stress_profiles(g,n,ss):
    base,stress=ss.spawn(2)
    rng=np.random.default_rng(stress)
    profiles=scenarios(g.zones,24,n,base,"transfer")
    for x in profiles:
        d=x.demand.copy()
        ren=x.renewable.copy()
        hit=rng.choice(g.zones,size=2,replace=False)
        h=int(rng.integers(13,20))
        d[hit,h:h+4]+=rng.uniform(9.,19.,(2,1))
        ren[hit,h-2:h+4]*=rng.uniform(.55,.90,(2,1))
        yield replace(x,demand=d,renewable=ren)


def run(seed,out,ntrain,nval,ntest,steps,transfer_zones=None,three_plans=False):
    out.mkdir(parents=True,exist_ok=False)
    g=grid()
    tr,va,te=np.random.SeedSequence(seed).spawn(3)
    rng=np.random.default_rng(seed+93)
    proj=np.random.default_rng(5507).normal(0.,.55,(9,8))
    train=[prep(g,x,proj) for x in scenarios(3,24,ntrain,tr,"train")]
    val=[prep(g,x,proj) for x in scenarios(3,24,nval,va,"val")]
    gg=g if transfer_zones is None else transfer_grid(transfer_zones)
    test_x=scenarios(3,24,ntest,te,"test") if transfer_zones is None else stress_profiles(gg,ntest,te)
    test=[prep(gg,x,proj) for x in test_x]
    train_anchor=np.stack([evaluate(g,s) for s in train])
    val_anchor=np.stack([evaluate(g,s) for s in val])
    test_anchor=np.stack([evaluate(gg,s) for s in test])
    fixed_outputs=np.stack([np.stack([evaluate(g,s,coef=c) for s in train]) for c in CONFIGS])
    if three_plans:
        pairs=[(i,j) for i in range(len(CONFIGS)) for j in range(len(CONFIGS)) if i!=j]
        i,j=min(pairs,key=lambda ij:verified(verified(train_anchor,fixed_outputs[ij[0]]),
                                           fixed_outputs[ij[1]])[:,0].mean())
        fixed,second=CONFIGS[i],CONFIGS[j]
        train_anchor=verified(train_anchor,fixed_outputs[i])
        val_anchor=verified(val_anchor,np.stack([evaluate(g,s,coef=fixed) for s in val]))
        test_anchor=verified(test_anchor,np.stack([evaluate(gg,s,coef=fixed) for s in test]))
    else:
        i=int(np.argmin([verified(train_anchor,v)[:,0].mean() for v in fixed_outputs]))
        fixed,second=CONFIGS[i],CONFIGS[i]
    def loss(w,idx):
        y=np.stack([evaluate(g,train[j],w=w) for j in idx])-train_anchor[idx]
        return float(np.mean(y[:,0]+500.*np.maximum(y[:,1],0.)+350.*np.maximum(y[:,2],0.))
                     +15.*(w@w))
    w=np.zeros(train[0][4].shape[-1])
    checkpoints=[w.copy()]
    for k in range(steps):
        idx=rng.choice(len(train),size=6,replace=False)
        D=rng.normal(size=(6,w.size))
        D/=np.linalg.norm(D,axis=1)[:,None]
        sigma=.32 if k<steps//2 else .16
        gradient=np.array([loss(w+sigma*d,idx)-loss(w-sigma*d,idx) for d in D])@D
        norm=np.linalg.norm(gradient)
        if norm>1e-10:
            candidate=w-.16*gradient/norm
            if loss(candidate,idx)<loss(w,idx):
                w=candidate
        if k+1 in (steps//3,2*steps//3,steps):
            checkpoints.append(w.copy())
            print(json.dumps({"step":k+1,"weight_norm":float(np.linalg.norm(w))}),flush=True)
    vi=int(np.argmin([verified(val_anchor,np.stack([evaluate(g,s,w=p) for s in val]))[:,0].mean()
                      for p in checkpoints]))
    predictions=np.stack([evaluate(gg,s,w=checkpoints[vi]) for s in test])
    arms={"fixed_multicycle":test_anchor,
          "fixed_verified":verified(test_anchor,np.stack([evaluate(gg,s,coef=second) for s in test])),
          "learned_verified":verified(test_anchor,predictions),
          "learned_without_check":predictions}
    np.savez(out/"weights.npz",projection=proj,weights=checkpoints[vi],fixed_candidate=fixed)
    info=dict(seed=seed,n=ntest,training_days=ntrain,validation_days=nval,steps=steps,test_zones=gg.zones,
              fixed_candidate=fixed,second_candidate=second,evaluation_budget=3 if three_plans else 2,selected_checkpoint=vi,
              means={name:dict(zip(KEYS,array.mean(0).tolist())) for name,array in arms.items()},
              days=[dict(id=s[0].id,**{name:dict(zip(KEYS,array[j].tolist()))
                    for name,array in arms.items()}) for j,s in enumerate(test)])
    (out/"summary.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in info.items() if k!="days"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--train",type=int,default=56)
    p.add_argument("--val",type=int,default=24)
    p.add_argument("--test",type=int,default=40)
    p.add_argument("--steps",type=int,default=24)
    p.add_argument("--transfer-zones",type=int)
    p.add_argument("--three-plans",action="store_true")
    a=p.parse_args()
    run(a.seed,a.out,a.train,a.val,a.test,a.steps,a.transfer_zones,a.three_plans)

