"""Deterministic network-aware baseline for the residual-learning experiments."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .coupled_grid import commitment, decode, reserve_headroom, slices, validate, widths
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid, metrics, reference_commands


def routes(g):
    adj=[[] for _ in range(g.zones)]
    for j,(a,b,_) in enumerate(g.lines):
        adj[a].append((b,j,1))
        adj[b].append((a,j,-1))
    paths={}
    for s in range(g.zones):
        stack=[(s,())]
        seen={s}
        for z,path in stack:
            for dest,j,sign in adj[z]:
                if dest in seen:
                    continue
                seen.add(dest)
                q=path+((j,sign),)
                paths[s,dest]=q
                stack.append((dest,q))
    return paths


def dispatch_controls(g,x,bits,usable=1.):
    """Offer spare power by marginal cost, match to expensive displaced supply.

    Uses one feasible path per origin-destination pair. This is a one-pass
    heuristic, not a min-cost-flow implementation or an optimizer. Reserve
    exchange remains zero; the optional usable fraction holds back capacity.
    """
    t=x.T
    on=commitment(g,np.asarray(bits).reshape(len(g.plants),t))
    paths=routes(g)
    fraction=np.broadcast_to(np.asarray(usable,dtype=float),(len(g.lines),t))
    if not np.all(np.isfinite(fraction)) or np.any((fraction<0.)|(fraction>1.)):
        raise ValueError("Invalid usable line fraction")
    cap=fraction*np.asarray([l[2] for l in g.lines],float)[:,None]
    line=np.zeros((len(g.lines),t))
    by_zone=[sorted([i for i,q in enumerate(g.plants) if q.zone==z],
                    key=lambda i:(g.plants[i].fuel,i)) for z in range(g.zones)]
    upper=np.zeros_like(on,dtype=float)
    up=np.array([p.up for p in g.plants])
    down=np.array([p.down for p in g.plants])
    p=np.zeros_like(upper)
    for i,pl in enumerate(g.plants):
        next_off=None
        for h in range(t-1,-1,-1):
            if not on[i,h]:
                next_off=h
            else:
                upper[i,h]=pl.capacity if next_off is None else min(pl.capacity,(next_off-h)*pl.down)
    prev=np.zeros(len(g.plants))
    for h in range(t):
        lo=np.maximum(0.,prev-down)
        hi=np.maximum(lo,np.minimum(upper[:,h],prev+up))
        sells=[]
        buys=[]
        for z,order in enumerate(by_zone):
            remain=x.demand[z,h]-sum(lo[i] for i in order)
            if remain<0.:
                sells.append([-g.spill_price,z,-remain])
            remain=max(0.,remain)
            segments=[(0.,x.renewable[z,h])]+[(g.plants[i].fuel,hi[i]-lo[i]) for i in order]
            for price,width in segments:
                paid=min(width,remain)
                remain-=paid
                if width-paid>1e-8:
                    sells.append([price,z,width-paid])
                if paid>1e-8 and price>0.:
                    buys.append([price,z,paid])
            if remain>1e-8:
                buys.append([g.backup_price,z,remain])
        trades=[]
        for i,(buy,dst,_) in enumerate(buys):
            for j,(sell,src,_) in enumerate(sells):
                if buy>sell+1e-8 and (src,dst) in paths:
                    path=paths[src,dst]
                    trades.append((-(buy-sell),len(path),i,j,path))
        imports=np.zeros(g.zones)
        for _,_,i,j,path in sorted(trades):
            dst=buys[i][1]
            src=sells[j][1]
            power=min(buys[i][2],sells[j][2],*(cap[jj,h]-sign*line[jj,h] for jj,sign in path))
            if power<=1e-8:
                continue
            buys[i][2]-=power
            sells[j][2]-=power
            imports[dst]+=power
            imports[src]-=power
            for jj,sign in path:
                line[jj,h]+=sign*power
        for z,order in enumerate(by_zone):
            remain=max(0.,x.demand[z,h]-x.renewable[z,h]-imports[z]-sum(lo[i] for i in order))
            for i in order:
                margin=min(remain,hi[i]-lo[i])
                p[i,h]=lo[i]+margin
                remain-=margin
        prev=p[:,h]
    a=np.full(widths(g,x)[1],.5)
    sl=slices(g,t)
    a[sl[1]]=1.
    full=np.asarray([l[2] for l in g.lines],float)[:,None]
    a[sl[4]]=(.5+.5*line/full).ravel()
    return a,p


def reserve_controls(g,x,bits,a):
    """Match neighboring surplus headroom to deficits in remaining line capacity."""
    q=decode(g,x,bits,a,residual=True)
    sl=slices(g,x.T)
    available=reserve_headroom(g,q.on,q.p)
    goal=q.reserve.copy()
    want=q.reserve_shortfall.copy()
    extra=available-goal
    target=np.zeros_like(q.reserve_flow)
    for j,(src,dst,cap) in enumerate(g.lines):
        for sender,receiver,sign in ((src,dst,1),(dst,src,-1)):
            team=[i for i,pl in enumerate(g.plants) if pl.zone==sender]
            remaining=np.maximum(0.,cap-np.abs(q.flow[j])-np.abs(target[j]))
            move=np.minimum(np.minimum(want[receiver],extra[team].sum(axis=0)),remaining)
            target[j]+=sign*move
            want[receiver]-=move
            for i in team:
                take=np.minimum(move,extra[i])
                goal[i]+=take
                extra[i]-=take
                move-=take

    ctl=a.copy()
    new_r=ctl[sl[5]].reshape(goal.shape)
    ratio=np.divide(goal-q.reserve,available-q.reserve,out=np.zeros_like(goal),where=available>q.reserve)
    new_r[:]=.5+.5*ratio
    wire=ctl[sl[6]].reshape(target.shape)
    free=np.zeros_like(x.demand)
    for i,pl in enumerate(g.plants):
        free[pl.zone]+=goal[i]
    for j,(src,dst,cap) in enumerate(g.lines):
        sender=np.where(target[j]>=0.,free[src],free[dst])
        maxflow=np.minimum(sender,np.maximum(0.,cap-np.abs(q.flow[j])))
        f=np.divide(target[j],maxflow,out=np.zeros(x.T),where=maxflow>0.)
        wire[j]=.5+.5*f
        free[src]-=np.maximum(0.,target[j])
        free[dst]-=np.maximum(0.,-target[j])
    p=decode(g,x,bits,ctl,residual=True)
    if not np.allclose(p.reserve_flow,target,atol=1e-7) or not np.allclose(p.reserve_shortfall,want,atol=1e-7):
        raise RuntimeError("Reserve transfers did not reproduce their schedule")
    return p


def compare(out,seeds,n):
    out.mkdir(parents=True,exist_ok=False)
    g=grid()
    rows=[]
    for seed in seeds:
        _,te=np.random.SeedSequence(seed).spawn(2)
        for x in scenarios(3,24,n,te,"test"):
            b=reference_commands(g,x)
            a,p=dispatch_controls(g,x,b)
            local=a.copy()
            local[slices(g,x.T)[4]]=.5
            q0=decode(g,x,b,local,residual=True)
            q1=decode(g,x,b,a,residual=True)
            q2=reserve_controls(g,x,b,a)
            if not np.allclose(p,q1.p,atol=1e-7) or not all(validate(g,x,q) for q in (q0,q1,q2)):
                raise RuntimeError("Heuristic schedule did not verify")
            rows.append(dict(seed=seed,id=x.id,local=metrics(g,x,q0),network=metrics(g,x,q1),network_reserve=metrics(g,x,q2)))
    modes=("local","network","network_reserve")
    summary=dict(n=len(rows),seeds=seeds,
                 mean={m:{k:mean(r[m][k] for r in rows) for k in rows[0][m]} for m in modes},
                 cost_wins=sum(r["network"]["cost"]<r["local"]["cost"]-1e-8 for r in rows),
                 reserve_wins=sum(r["network"]["reserve"]<r["local"]["reserve"]-1e-8 for r in rows))
    for seed in seeds:
        print(seed,{m:mean(r[m]["cost"] for r in rows if r["seed"]==seed) for m in modes},flush=True)
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (out/"days.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",required=True)
    p.add_argument("--test",type=int,default=32)
    a=p.parse_args()
    compare(a.out,a.seeds,a.test)
