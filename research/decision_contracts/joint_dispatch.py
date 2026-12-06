"""Physical decoder and independent arithmetic verifier for full joint decisions."""
from dataclasses import dataclass

import numpy as np

from .uc import Problem


@dataclass(frozen=True)
class Storage:
    capacity: float=30.
    power: float=20.
    efficiency: float=.92


@dataclass(frozen=True)
class Grid:
    thermal: Problem=Problem()
    battery: Storage=Storage()
    neutral_centered: bool=False


@dataclass(frozen=True)
class Plan:
    on: np.ndarray
    supplies: np.ndarray   # renewable, thermal rows, import, emergency
    soc: np.ndarray        # includes time zero
    charge: np.ndarray
    discharge: np.ndarray


def dimensions(grid,x):
    return len(grid.thermal.units)*x.T,(len(grid.thermal.units)+2)*x.T+x.T-1


def features(x,start):
    return np.r_[x.features(),start]


def decode(grid,x,start,on,controls):
    """Fixed arithmetic network output layer; no cost ordering or optimization."""
    p=grid.thermal
    b=grid.battery
    t=x.T
    g=len(p.units)
    d=np.asarray(x.demand)
    re=np.asarray(x.renewable)
    if not 0<=start<=b.capacity or not 0<b.efficiency<=1 or not b.power>0:
        raise ValueError("Invalid battery")
    # Conservative domain guaranteeing any decoded battery motion can be balanced,
    # even with both thermal units off and no renewable production.
    if min(d)<b.power or max(d)+b.power>p.imports+p.emergency:
        raise ValueError("Scenario outside decoder's guaranteed power envelope")
    on=np.asarray(on)
    controls=np.asarray(controls,float)
    if on.size!=g*t or np.any((on!=0)&(on!=1)) or not np.all(np.isfinite(controls)):
        raise ValueError("Invalid output")
    if len(controls)!=dimensions(grid,x)[1]:
        raise ValueError("Incorrect continuous head width")
    controls=np.clip(controls,0,1)
    on=on.reshape(g,t).astype(int)
    z=controls[:t-1]
    sc=controls[t-1:].reshape(g+2,t)
    soc=np.empty(t+1)
    soc[0]=start
    for k in range(t):
        left=t-k-1
        lo=max(0.,soc[k]-b.power/b.efficiency,start-left*b.power*b.efficiency)
        hi=min(b.capacity,soc[k]+b.power*b.efficiency,start+left*b.power/b.efficiency)
        if lo>hi+1e-8:
            raise RuntimeError("Terminal reserve invariant failed")
        if not left:
            soc[k+1]=start
        elif grid.neutral_centered:
            neutral=np.clip(soc[k],lo,hi)
            zt=z[k]
            soc[k+1]=(lo+2*zt*(neutral-lo) if zt<.5 else neutral+(2*zt-1)*(hi-neutral))
        else:
            soc[k+1]=lo+z[k]*(hi-lo)
    delta=np.diff(soc)
    charge=np.maximum(0,delta)/b.efficiency
    discharge=np.maximum(0,-delta)*b.efficiency
    remaining=d+charge-discharge
    caps=np.vstack((re,np.asarray([u.capacity for u in p.units])[:,None]*on,
                    np.full(t,p.imports),np.full(t,p.emergency)))
    rows=[]
    for i,f in enumerate(sc):
        lo=np.maximum(0,remaining-np.sum(caps[i+1:],axis=0))
        hi=np.minimum(remaining,caps[i])
        use=lo+f*np.maximum(0,hi-lo)
        rows.append(use)
        remaining=np.maximum(0,remaining-use)
    return Plan(on,np.vstack((*rows,remaining)),soc,charge,discharge)


def evaluate(grid,x,start,q,tol=1e-7):
    """Return (feasible, cost), verifying physical quantities without a solver."""
    p=grid.thermal
    b=grid.battery
    k=len(p.units)
    t=x.T
    on,y,s,ch,dis=q.on,q.supplies,q.soc,q.charge,q.discharge
    if (on.shape!=(k,t) or y.shape!=(k+3,t) or s.shape!=(t+1,) or
        ch.shape!=(t,) or dis.shape!=(t,) or
        not all(np.all(np.isfinite(a)) for a in (on,y,s,ch,dis)) or
        np.any((on!=0)&(on!=1))):
        return False,None
    d=np.asarray(x.demand)
    caps=np.vstack((x.renewable,np.asarray([u.capacity for u in p.units])[:,None]*on,
                    np.full(t,p.imports),np.full(t,p.emergency)))
    good=(np.all(y>=-tol) and np.all(y<=caps+tol) and
          np.all(s>=-tol) and np.all(s<=b.capacity+tol) and
          np.all(ch>=-tol) and np.all(dis>=-tol) and
          np.all(ch<=b.power+tol) and np.all(dis<=b.power+tol) and
          np.all(np.minimum(ch,dis)<=tol) and abs(s[0]-start)<=tol and abs(s[-1]-start)<=tol and
          np.max(np.abs(np.diff(s)-b.efficiency*ch+dis/b.efficiency))<=tol and
          np.max(np.abs(y.sum(axis=0)+dis-ch-d))<=tol)
    if not good:
        return False,None
    switches=np.maximum(0,np.diff(on,axis=1,prepend=0))
    cost=sum(u.variable*y[1+j].sum()+u.online*on[j].sum()+u.startup*switches[j].sum()
             for j,u in enumerate(p.units))
    return True,float(cost+np.dot(x.price,y[-2])+p.emergency_price*y[-1].sum())

