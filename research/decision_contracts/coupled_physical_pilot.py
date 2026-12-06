"""Matched physical-move learning and local reachability audit; no solver."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from .coupled_grid import slices, widths, operating_cost, validate
from .coupled_pilot import scenarios
from .coupled_residual_pilot import evaluate, grid, reference_commands, run
from .joint_contrast import action_key


def merge(u,a,*edits):
    v=u.copy()
    y=a.copy()
    for b,c,_ in edits:
        bm=b!=u
        cm=np.abs(c-a)>1e-10
        v[bm]=b[bm]
        y[cm]=c[cm]
    return v,y


def action_bank(g,x,base,u,a,rng,q,budget):
    """Primitives each change one device/service trajectory, not one logit."""
    a=np.clip(a,0.,1.)
    t=x.T
    sl=slices(g,t)
    marg=np.full_like(x.demand,g.backup_price)
    for i,pl in enumerate(g.plants):
        active=q.on[i].astype(bool)
        inc=np.diff(q.p[i],prepend=0.)
        usable=active&(q.p[i]<pl.capacity-1e-4)&(inc<pl.up-1e-4)
        marg[pl.zone,usable]=np.minimum(marg[pl.zone,usable],pl.fuel)
    marg=np.where(q.backup>1e-4,g.backup_price,marg)
    marg=np.where(q.spill>1e-4,-g.spill_price,marg)
    net=x.demand-x.renewable
    pressure=q.backup+q.reserve_shortfall
    candidates=[]
    bundles=[]
    cache={}
    def primitive(name,bits=None,continuous=None):
        v,y=u.copy(),a.copy()
        for i,k in (bits or ()):
            v[i]=k
        for i,k in (continuous or ()):
            y[i]=np.clip(k,0.,1.)
        item=(v,y,name)
        key=action_key(v,y)
        if key!=action_key(u,a) and key not in cache:
            candidates.append(item)
            cache[key]=item
        return item
    def bundle(name,*args):
        v,y=merge(u,a,*args)
        keys=set(action_key(r[0],r[1]) for r in args)
        if len(keys)<2 or action_key(v,y) in keys or any(k not in cache for k in keys):
            return
        bundles.append(((v,y,name),args))
    for j,(src,dst,cap) in enumerate(g.lines):
        for direction in (1,-1):
            o,d=(src,dst) if direction==1 else (dst,src)
            ranks=np.argsort(-(marg[d]-marg[o]+1.5*(net[d]-net[o])))
            for h in ranks[:3]:
                for amp in (.22,.48):
                    window=range(max(0,h-1),min(t,h+2))
                    flow=primitive("energy",continuous=[(sl[4].start+j*t+k,
                        a[sl[4].start+j*t+k]+direction*amp) for k in window])
                    reserve=primitive("wire_reserve",continuous=[(sl[6].start+j*t+k,
                        .5+direction*.42) for k in window])
                    bundle("energy_with_reserve",flow,reserve)
    for z in range(g.zones):
        rank=np.argsort(-(20*pressure[z]+marg[z]+2*net[z]))
        for h in rank[:4]:
            if h>=2:
                pre=min(range(max(0,h-6),h),key=lambda k:(marg[z,k]+net[z,k],k))
                battery=primitive("battery_cycle",continuous=[
                    (sl[2].start+z*t+pre,.94),(sl[2].start+z*t+h,.08)])
                if z>0:
                    j=z-1
                    incoming=primitive("energy",continuous=[(sl[4].start+j*t+pre,.88)])
                    bundle("charge_with_import",battery,incoming)
            if h<t-1:
                post=min(range(h+1,min(t,h+6)),key=lambda k:(marg[z,k]+net[z,k],k))
                dr=primitive("dr_cycle",continuous=[
                    (sl[3].start+z*t+h,.94),(sl[3].start+z*t+post,.05)])
                if z>0:
                    j=z-1
                    incoming=primitive("energy",continuous=[(sl[4].start+j*t+h,.88)])
                    bundle("defer_with_import",dr,incoming)
            pl=2*z+1
            hours=range(max(0,h-2),min(t,h+2))
            peaker=primitive("commitment",bits=[(pl*t+k,1-base[pl*t+k]) for k in hours])
            reserve=primitive("local_reserve",continuous=[(sl[5].start+pl*t+k,.94) for k in hours])
            bundle("commitment_with_reserve",peaker,reserve)
            release=primitive("commitment",bits=[(pl*t+k,base[pl*t+k]) for k in hours])
            if z>0:
                j=z-1
                incoming=primitive("energy",continuous=[(sl[4].start+j*t+k,.94) for k in hours])
                bundle("replace_peaker_with_import",release,incoming)
    if len(g.lines)==2:
        for direction in (1,-1):
            o,d=(0,2) if direction==1 else (2,0)
            for h in np.argsort(-(marg[d]-marg[o]+2*(net[d]-net[o])))[:5]:
                window=range(max(0,h-1),min(t,h+2))
                a0=primitive("energy",continuous=[(sl[4].start+k,.5+direction*.45) for k in window])
                a1=primitive("energy",continuous=[(sl[4].start+t+k,.5+direction*.45) for k in window])
                bundle("two_hop_energy",a0,a1)

    pool={}
    groups={}
    def put(r):
        key=action_key(r[0],r[1])
        pool.setdefault(key,r)
        return key
    # Cover all represented group types before adding other alternatives;
    # every constituent is retained and independently scored in both arms.
    names=sorted({b[0][2] for b in bundles})
    ranked={n:[bundles[j] for j in rng.permutation(len(bundles)) if bundles[j][0][2]==n] for n in names}
    for depth in range(3):
        for n in names:
            if depth>=len(ranked[n]):
                continue
            r,parts=ranked[n][depth]
            k=action_key(r[0],r[1])
            ks={action_key(p[0],p[1]) for p in parts}
            if len(pool)+len(({k}|ks)-pool.keys())>budget*2//3:
                continue
            if k in cache:
                continue
            for p in parts:
                put(p)
            groups[put(r)]=tuple(sorted(ks))
    for j in rng.permutation(len(candidates)):
        if len(pool)==budget:
            break
        put(candidates[j])
    j=0
    while len(pool)<budget:
        y=a.copy()
        y[j%len(y)]=rng.random()
        put((u,y,"coordinate_pad"))
        j+=1
    return tuple(pool.items()),groups


def audit(out,seed,n,budget):
    """Compare local reachability at a shared frozen policy; never used for fit."""
    _,te=np.random.SeedSequence(seed).spawn(2)
    g=grid(True)
    rows=[]
    for j,x in enumerate(scenarios(3,24,n,te,"test")):
        base=reference_commands(g,x)
        bits=np.zeros_like(base)
        a=np.full(widths(g,x)[1],.5)
        a[slices(g,x.T)[1]]=1.
        q0=evaluate(g,x,base,bits,a)
        p,groups=action_bank(g,x,base,bits,a,np.random.default_rng(seed+j),q0,budget)
        c0=operating_cost(g,q0)
        costs={}
        guard={}
        types={}
        for k,(b,y,kind) in p:
            q=evaluate(g,x,base,b,y)
            if not validate(g,x,q):
                raise RuntimeError("Bad physical proposal")
            costs[k]=operating_cost(g,q)
            guard[k]=(q.backup.sum()<=q0.backup.sum()+1e-8 and
                      q.reserve_shortfall.sum()<=q0.reserve_shortfall.sum()+1e-8)
            types[k]=kind
        cp=min([c0]+[v for k,v in costs.items() if k not in groups])
        cm=min([c0]+list(costs.values()))
        gp=min([c0]+[v for k,v in costs.items() if k not in groups and guard[k]])
        gm=min([c0]+[v for k,v in costs.items() if guard[k]])
        best=min(costs,key=costs.get)
        strict=[k for k,parts in groups.items() if costs[k]<c0-1. and
                all(costs[p]>=c0-1e-8 for p in parts)]
        rows.append(dict(id=x.id,baseline=c0,primitive=cp,mixed=cm,guard_primitive=gp,
                         guard_mixed=gm,winner=types[best],strict=[types[k] for k in strict],
                         group_count=len(groups),candidates=len(costs)))
    keys=("baseline","primitive","mixed","guard_primitive","guard_mixed","group_count","candidates")
    summary=dict(seed=seed,n=n,mean={k:mean(r[k] for r in rows) for k in keys},
                 mixed_better=sum(r["mixed"]<r["primitive"]-1e-8 for r in rows),
                 guard_mixed_better=sum(r["guard_mixed"]<r["guard_primitive"]-1e-8 for r in rows),
                 strict_days=sum(bool(r["strict"]) for r in rows),
                 strict_types=dict(Counter(k for r in rows for k in r["strict"])))
    out.mkdir(parents=True,exist_ok=False)
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (out/"days.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--train",type=int,default=32)
    p.add_argument("--test",type=int,default=32)
    p.add_argument("--starts",type=int,default=2)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--budget",type=int,default=48)
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    if a.audit:
        audit(a.out,a.seed,a.test,a.budget)
    else:
        run(a.out,a.seed,a.train,a.test,a.starts,a.epochs,a.budget,True,pool_factory=action_bank)
