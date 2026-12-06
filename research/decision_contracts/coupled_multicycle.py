"""Multiple full-day flexibility cycles, with a matched one-cycle reference."""
import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .coupled_anticipatory import flex_controls, neutral, scheduled, cycle_states
from .coupled_grid import validate
from .coupled_network_merit import dispatch_controls, reserve_controls
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid, metrics, reference_commands

ANCHOR=(1.,1.,1,.90)
OPTIONS=tuple(product((1,2,4,8),(1,2,4,8),(.55,.8,1.)))


def spread_inventory(prices, initial, cap, raise_cap, fall_cap, max_pairs,
                     allow_reverse, eta=1., hurdle=0., strength=1.):
    """Match fixed periods by proxy spread and fill only feasible inventory increments."""
    t=len(prices)
    states=np.full(t+1,initial,dtype=float)
    pairs=[]
    for a in range(t-1):
        for b in range(a+1,t):
            s1=prices[b]*eta**2-prices[a]-hurdle
            s2=prices[a]*eta**2-prices[b]-hurdle
            if s1>0:
                pairs.append((float(s1),a,b,1))
            if allow_reverse and s2>0:
                pairs.append((float(s2),a,b,-1))
    pairs.sort(key=lambda i:(-i[0],i[1],i[2],i[3]))
    count=0
    for _,a,b,sign in pairs:
        moves=np.diff(states)
        if sign>0:
            up,down=a,b
            limit=cap-float(np.max(states[a+1:b+1]))
        else:
            up,down=b,a
            limit=float(np.min(states[a+1:b+1]))
        # Don't cancel a previously scheduled action at either endpoint.
        if moves[up]<-1e-8 or moves[down]>1e-8:
            continue
        amount=min(limit,float(raise_cap[up]-moves[up]),float(fall_cap[down]+moves[down]))
        if amount<=1e-8:
            continue
        states[a+1:b+1]+=sign*amount*strength
        count+=1
        if count==max_pairs:
            break
    return states


def options_plan(g,x,ctx,option,*,fixed_anchor_commitment=False,prices_override=None):
    nb,nd,strength=option
    if option==(1,1,1.) and prices_override is None:
        return scheduled(g,x,ctx,ANCHOR)
    prices=ctx[3] if prices_override is None else prices_override
    ss0,d0=cycle_states(g,x,prices,1.,1.)
    ss=ss0.copy(); debt=d0.copy()
    for z in range(g.zones):
        if nb>1 or strength<1.:
            ss[z]=spread_inventory(prices[z],x.start_soc[z],g.battery_energy,
                                    np.full(x.T,g.battery_power*g.eta),
                                    np.full(x.T,g.battery_power/g.eta),
                                    nb,True,eta=g.eta,strength=strength)
        if nd>1 or strength<1.:
            # Demand shift values a reduction at the first (high-price) endpoint.
            debt[z]=spread_inventory(-prices[z],0.,g.dr_backlog,
                                    np.minimum(g.dr_cap,.3*x.demand[z]),
                                    np.full(x.T,g.dr_recovery),
                                    nd,False,hurdle=g.dr_price,strength=strength)
    diff=np.diff(ss,axis=1)
    net=x.demand+np.maximum(diff,0.)/g.eta+np.minimum(diff,0.)*g.eta-np.diff(debt,axis=1)
    if fixed_anchor_commitment:
        bits=scheduled(g,x,ctx,ANCHOR,with_controls=True)[0]
    else:
        bits=reference_commands(g,replace(x,demand=np.maximum(net,0.)))
        commands=bits.reshape(len(g.plants),x.T)
        for i in range(1,len(g.plants),2):
            commands[i,:-1]|=commands[i,1:].copy()
    a,_=dispatch_controls(g,replace(x,demand=net),bits,usable=.90)
    q=reserve_controls(g,x,bits,flex_controls(g,x,a,ss,debt))
    if not validate(g,x,q) or not np.allclose(q.soc,ss) or not np.allclose(q.debt,debt):
        raise RuntimeError("Bad multi-cycle arithmetic schedule")
    return q


def run(seed,out,ntrain,ntest,*,fixed_anchor_commitment=False):
    out.mkdir(parents=True,exist_ok=False)
    g=grid()
    tr,te=np.random.SeedSequence(seed).spawn(2)
    train=scenarios(3,24,ntrain,tr,"train")
    test=scenarios(3,24,ntest,te,"test")
    def batch(xs,opts):
        v=[]
        for x in xs:
            ctx=neutral(g,x)
            v.append([metrics(g,x,options_plan(g,x,ctx,k,fixed_anchor_commitment=fixed_anchor_commitment)) for k in opts])
        return v
    train_rows=batch(train,OPTIONS)
    k0=OPTIONS.index((1,1,1.))
    def avg(rs,i,key):
        return mean(r[i][key] for r in rs)
    f=[i for i in range(len(OPTIONS)) if all(avg(train_rows,i,k)<=avg(train_rows,k0,k)+1e-7 for k in ("backup","reserve"))]
    ib=min(f,key=lambda i:avg(train_rows,i,"cost"))
    i_b=min([i for i in f if OPTIONS[i][1]==1]+[k0],key=lambda i:avg(train_rows,i,"cost"))
    i_d=min([i for i in f if OPTIONS[i][0]==1]+[k0],key=lambda i:avg(train_rows,i,"cost"))
    keys=("anchor","battery_family","debt_family","both")
    selected=dict(zip(keys,[OPTIONS[i] for i in (k0,i_b,i_d,ib)]))
    rows=batch(test,list(selected.values()))
    s=dict(seed=seed,n=ntest,selected=selected,
           means={name:{k:avg(rows,i,k) for k in rows[0][i]} for i,name in enumerate(keys)},
           paired_days=[dict(id=x.id,**dict(zip(keys,row))) for x,row in zip(test,rows,strict=True)])
    (out/"summary.json").write_text(json.dumps(s,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in s.items() if k!="paired_days"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--train",type=int,default=48)
    p.add_argument("--test",type=int,default=40)
    p.add_argument("--fixed-anchor-commitment",action="store_true")
    a=p.parse_args()
    run(a.seed,a.out,a.train,a.test,fixed_anchor_commitment=a.fixed_anchor_commitment)

