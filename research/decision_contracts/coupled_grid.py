"""Multi-zone unit commitment, with ramps and energy-neutral demand response."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Plant:
    zone: int
    capacity: float
    up: float
    down: float
    fuel: float
    online: float
    startup: float
    min_on: int=1


@dataclass(frozen=True)
class Grid:
    zones: int
    plants: tuple[Plant,...]
    lines: tuple[tuple[int,int,float],...]
    battery_energy: float=30.
    battery_power: float=15.
    eta: float=.92
    dr_cap: float=12.
    dr_backlog: float=30.
    dr_recovery: float=10.
    dr_price: float=5.
    backup_price: float=320.
    spill_price: float=80.
    reserve_fraction: float=.10
    reserve_window: float=.50
    reserve_price: float=3.
    reserve_shortfall_price: float=160.


@dataclass(frozen=True)
class Profile:
    id: str
    demand: np.ndarray
    renewable: np.ndarray
    start_soc: np.ndarray

    @property
    def T(self):
        return self.demand.shape[1]

    def features(self):
        return np.r_[self.demand.ravel(),self.renewable.ravel(),self.start_soc]


@dataclass(frozen=True)
class Plan:
    on: np.ndarray
    p: np.ndarray
    renewable: np.ndarray
    flow: np.ndarray
    soc: np.ndarray
    charge: np.ndarray
    discharge: np.ndarray
    debt: np.ndarray
    deferred: np.ndarray
    recovered: np.ndarray
    backup: np.ndarray
    spill: np.ndarray
    reserve: np.ndarray
    reserve_flow: np.ndarray
    reserve_shortfall: np.ndarray


def grid_case(zones,strong):
    plants=tuple(Plant(z,75.,14. if strong else 75.,12. if strong else 75.,
                       28.+23*z,35.,250.+80*z,min_on=3 if strong else 1)
                 for z in range(zones))
    return Grid(zones,plants,tuple((z,z+1,17. if strong else 70.) for z in range(zones-1)),
                dr_backlog=24. if strong else 80.,dr_recovery=7. if strong else 20.)


def widths(g,x):
    return len(g.plants)*x.T,(2*len(g.plants)+2*len(g.lines)+3*g.zones)*x.T


def slices(g,t):
    n=len(g.plants)*t
    z=g.zones*t
    l=len(g.lines)*t
    return tuple(slice(a,b) for a,b in [(0,n),(n,n+z),(n+z,n+2*z),
                                       (n+2*z,n+3*z),(n+3*z,n+3*z+l),
                                       (n+3*z+l,2*n+3*z+l),(2*n+3*z+l,2*n+3*z+2*l)])


def centered(lo,hi,neutral,control):
    mid=np.clip(neutral,lo,hi)
    return mid+np.where(control<.5,(2*control-1)*(mid-lo),(2*control-1)*(hi-mid))


def commitment(g,commands):
    """Latch legal starts through minimum up time; no incomplete terminal start."""
    on=np.zeros_like(commands,dtype=int)
    for i,plant in enumerate(g.plants):
        until=0
        for t in range(commands.shape[1]):
            if t<until:
                on[i,t]=1
            elif commands[i,t] and (t>0 and on[i,t-1] or t+plant.min_on<=commands.shape[1]):
                on[i,t]=1
                if t==0 or not on[i,t-1]:
                    until=t+plant.min_on
    return on


def dispatch_thermal(g,on,control):
    # Upper envelope imposed by known shutdowns. This guarantees the downward
    # ramp will be satisfiable even immediately before a commanded stop.
    t=on.shape[1]
    result=np.zeros_like(control)
    for i,u in enumerate(g.plants):
        upper=np.empty(t)
        next_off=None
        for h in range(t-1,-1,-1):
            if not on[i,h]:
                next_off=h
                upper[h]=0.
            else:
                upper[h]=u.capacity if next_off is None else min(u.capacity,(next_off-h)*u.down)
        prev=0.
        for h in range(t):
            lo=max(0.,prev-u.down)
            hi=min(upper[h],prev+u.up)
            if lo>hi+1e-8:
                raise RuntimeError("Ramping reachability invariant")
            result[i,h]=lo+control[i,h]*max(0.,hi-lo)
            prev=result[i,h]
    return result


def dispatch_residual(g,on,demand,control):
    """Merit order within ramp envelopes, with learnable signed deviations."""
    n,t=on.shape
    upper=np.zeros((n,t))
    order=sorted(range(n),key=lambda i:(g.plants[i].fuel,i))
    by_zone=[tuple(i for i in order if g.plants[i].zone==z) for z in range(g.zones)]
    for i,pl in enumerate(g.plants):
        next_off=None
        for h in range(t-1,-1,-1):
            if not on[i,h]:
                next_off=h
            else:
                upper[i,h]=pl.capacity if next_off is None else min(pl.capacity,(next_off-h)*pl.down)
    p=np.zeros((n,t))
    prev=np.zeros(n)
    up=np.array([pl.up for pl in g.plants])
    down=np.array([pl.down for pl in g.plants])
    for h in range(t):
        lo=np.maximum(0.,prev-down)
        hi=np.maximum(lo,np.minimum(upper[:,h],prev+up))
        base=lo.copy()
        for z,order in enumerate(by_zone):
            remain=max(0.,demand[z,h]-sum(lo[i] for i in order))
            for i in order:
                margin=min(remain,hi[i]-lo[i])
                base[i]+=margin
                remain-=margin
        u=control[:,h]*2.-1.
        p[:,h]=base+u*np.where(u>=0.,hi-base,base-lo)
        prev=p[:,h]
    return p

def line_imports(g,f,t):
    a=np.zeros((g.zones,t))
    for j,(i,k,_) in enumerate(g.lines):
        a[i]-=f[j]
        a[k]+=f[j]
    return a


def reserve_headroom(g,on,p):
    return np.stack([np.maximum(0.,np.minimum(u.capacity*row-v,u.up*g.reserve_window))
                     for u,row,v in zip(g.plants,on,p,strict=True)])


def local_reserve(g,reserve,t):
    a=np.zeros((g.zones,t))
    for j,u in enumerate(g.plants):
        a[u.zone]+=reserve[j]
    return a


def deliverable_reserve(g,x,on,p,flow,unit,wires):
    """Single simultaneous upward delivery; no resale of imported reserve."""
    t=x.T
    r=reserve_headroom(g,on,p)*unit.reshape(len(g.plants),t)
    free=local_reserve(g,r,t)
    exports=np.zeros_like(flow)
    for j,(i,k,cap) in enumerate(g.lines):
        command=2*wires[j]-1
        residual=np.maximum(0.,cap-np.abs(flow[j]))
        hi=np.minimum(free[i],residual)
        lo=np.minimum(free[k],residual)
        exports[j]=np.where(command>=0,command*hi,command*lo)
        free[i]-=np.maximum(0.,exports[j])
        free[k]-=np.maximum(0.,-exports[j])
    reachable=local_reserve(g,r,t)+line_imports(g,exports,t)
    deficit=np.maximum(0.,x.demand*g.reserve_fraction-reachable)
    return r,exports,deficit


def decode(g,x,bits,controls,*,residual=False):
    t,z=x.T,g.zones
    bits=np.asarray(bits).reshape(len(g.plants),t)
    a=np.asarray(controls,float)
    if a.shape!=(widths(g,x)[1],) or not np.all(np.isfinite(a)) or np.any((bits!=0)&(bits!=1)):
        raise ValueError("Invalid policy action")
    a=np.clip(a,0.,1.)
    if (x.demand.shape!=(z,t) or x.renewable.shape!=(z,t) or x.start_soc.shape!=(z,)
        or not all(np.all(np.isfinite(v)) and np.all(v>=0) for v in (x.demand,x.renewable,x.start_soc))
        or np.any(x.start_soc>g.battery_energy)):
        raise ValueError("Invalid physical profile")
    therm,re,sto,dr,lf,res,rflow=[a[s] for s in slices(g,t)]
    on=commitment(g,bits)
    if not residual:
        p=dispatch_thermal(g,on,therm.reshape(-1,t))
    sto,dr=sto.reshape(z,t),dr.reshape(z,t)
    soc=np.zeros((z,t+1)); soc[:,0]=x.start_soc
    debt=np.zeros((z,t+1))
    # Positive debt represents energy already deferred and not yet recovered.
    # Available recovery after h caps debt, making zero terminal debt reachable.
    for h in range(t):
        left=t-h-1
        e=soc[:,h]
        lo=np.maximum.reduce([np.zeros(z),e-g.battery_power/g.eta,
                              x.start_soc-left*g.eta*g.battery_power])
        hi=np.minimum.reduce([np.full(z,g.battery_energy),e+g.eta*g.battery_power,
                              x.start_soc+left*g.battery_power/g.eta])
        soc[:,h+1]=centered(lo,hi,e,sto[:,h]) if left else x.start_soc
        b=debt[:,h]
        dlo=np.maximum(0.,b-g.dr_recovery)
        dhi=np.minimum(np.minimum(b+np.minimum(g.dr_cap,.30*x.demand[:,h]),g.dr_backlog),
                       left*g.dr_recovery)
        debt[:,h+1]=centered(dlo,dhi,b,dr[:,h]) if left else 0.
    ds=np.diff(soc,axis=1)
    charge,discharge=np.maximum(ds,0)/g.eta,np.maximum(-ds,0)*g.eta
    ds=np.diff(debt,axis=1)
    deferred,recovered=np.maximum(ds,0),np.maximum(-ds,0)
    caps=np.asarray([l[2] for l in g.lines],float)[:,None]
    flow=(2*lf.reshape(len(g.lines),t)-1)*caps
    if residual:
        demand=x.demand-x.renewable-deferred+recovered+charge-discharge-line_imports(g,flow,t)
        p=dispatch_residual(g,on,demand,therm.reshape(-1,t))
        available=reserve_headroom(g,on,p)
        target=g.reserve_fraction*x.demand
        rr=res.reshape(len(g.plants),t)
        ratios=np.zeros_like(available)
        for i,u in enumerate(g.plants):
            local=np.minimum(available[i],target[u.zone])
            target[u.zone]-=local
            reference=np.divide(local,available[i],out=np.zeros(t),where=available[i]>0.)
            ratios[i]=centered(0.,1.,reference,rr[i])
        res=ratios
    generation=np.zeros((z,t))
    for i,unit in enumerate(g.plants):
        generation[unit.zone]+=p[i]
    needed=x.demand-deferred+recovered+charge-discharge-generation-line_imports(g,flow,t)
    re=np.minimum(x.renewable,np.maximum(0.,needed))*re.reshape(z,t)
    shortage=needed-re
    reserve,rsflow,rsdef=deliverable_reserve(g,x,on,p,flow,res,rflow.reshape(len(g.lines),t))
    return Plan(on,p,re,flow,soc,charge,discharge,debt,deferred,recovered,
                np.maximum(shortage,0.),np.maximum(-shortage,0.),reserve,rsflow,rsdef)


def validate(g,x,q,tol=1e-7):
    """Independent checker for quantities, logic and terminal energy."""
    z,t=g.zones,x.T
    shape=(z,t)
    if (q.p.shape!=(len(g.plants),t) or q.on.shape!=q.p.shape or q.flow.shape!=(len(g.lines),t)
        or q.soc.shape!=(z,t+1) or q.debt.shape!=q.soc.shape
        or any(a.shape!=shape for a in (q.renewable,q.charge,q.discharge,q.deferred,
                                        q.recovered,q.backup,q.spill,q.reserve_shortfall))
        or q.reserve.shape!=q.p.shape or q.reserve_flow.shape!=q.flow.shape
        or any(not np.all(np.isfinite(a)) for a in q.__dict__.values())):
        return False
    def le(a,b):
        return np.all(a<=b+tol)
    def eq(a,b):
        return np.all(np.abs(a-b)<=tol)
    if np.any((q.on!=0)&(q.on!=1)):
        return False
    for i,u in enumerate(g.plants):
        if not (le(0,q.p[i]) and le(q.p[i],u.capacity*q.on[i])):
            return False
        step=np.diff(q.p[i],prepend=0.)
        starts=np.flatnonzero(np.diff(q.on[i],prepend=0)==1)
        if not le(step,u.up) or not le(-step,u.down):
            return False
        if any(h+u.min_on>t or not np.all(q.on[i,h:h+u.min_on]) for h in starts):
            return False
    gen=np.zeros(shape)
    for i,u in enumerate(g.plants):
        gen[u.zone]+=q.p[i]
    load=x.demand-q.deferred+q.recovered+q.charge-q.discharge+q.spill
    supply=gen+q.renewable+line_imports(g,q.flow,t)+q.backup
    cap=np.asarray([l[2] for l in g.lines])[:,None]
    export=np.zeros(shape)
    for j,(i,k,_) in enumerate(g.lines):
        export[i]+=np.maximum(q.reserve_flow[j],0.)
        export[k]+=np.maximum(-q.reserve_flow[j],0.)
    rlocal=local_reserve(g,q.reserve,t)
    reachable=rlocal+line_imports(g,q.reserve_flow,t)
    return bool(le(np.abs(q.flow)+np.abs(q.reserve_flow),cap)
                and le(0.,q.reserve) and le(q.reserve,reserve_headroom(g,q.on,q.p))
                and le(export,rlocal) and le(0.,q.reserve_shortfall)
                and le(g.reserve_fraction*x.demand,reachable+q.reserve_shortfall) and
                all(le(0,a) for a in (q.backup,q.spill,q.renewable,q.charge,q.discharge,
                                       q.soc,q.debt,q.deferred,q.recovered)) and le(q.renewable,x.renewable)
                and le(q.charge,g.battery_power) and le(q.discharge,g.battery_power)
                and eq(np.minimum(q.charge,q.discharge),0.)
                and le(q.soc,g.battery_energy) and eq(q.soc[:,0],x.start_soc) and eq(q.soc[:,-1],x.start_soc)
                and eq(np.diff(q.soc,axis=1),g.eta*q.charge-q.discharge/g.eta)
                and le(q.deferred,np.minimum(g.dr_cap,.30*x.demand)) and le(q.recovered,g.dr_recovery)
                and eq(np.minimum(q.deferred,q.recovered),0.)
                and le(q.debt,g.dr_backlog) and eq(q.debt[:,0],0.) and eq(q.debt[:,-1],0.)
                and eq(np.diff(q.debt,axis=1),q.deferred-q.recovered)
                and eq(q.deferred.sum(axis=1),q.recovered.sum(axis=1)) and eq(load,supply))


def operating_cost(g,q):
    variable=sum(u.fuel*np.sum(q.p[i])+u.online*np.sum(q.on[i])+
                 u.startup*np.count_nonzero(np.diff(q.on[i],prepend=0)==1)
                 for i,u in enumerate(g.plants))
    return float(variable+g.dr_price*q.deferred.sum()+g.backup_price*q.backup.sum()+g.spill_price*q.spill.sum()
                 +g.reserve_price*q.reserve.sum()+g.reserve_shortfall_price*q.reserve_shortfall.sum())


def active_limits(g,q,tol=1e-6):
    ramps=0
    for i,u in enumerate(g.plants):
        d=np.diff(q.p[i],prepend=0.)
        ramps+=int(np.sum(np.abs(d-u.up)<=tol)+np.sum(np.abs(d+u.down)<=tol))
    return dict(ramp=ramps,line=int(np.sum(np.abs(np.abs(q.flow)-np.asarray([l[2] for l in g.lines])[:,None])<=tol)),
                dr_recovery=int(np.sum(np.abs(q.recovered-g.dr_recovery)<=tol)),
                deferred=float(q.deferred.sum()),recovered=float(q.recovered.sum()),
                terminal_debt=float(np.max(np.abs(q.debt[:,-1]))),
                reserve_shortfall=float(q.reserve_shortfall.sum()),
                reserve_transfer=float(np.abs(q.reserve_flow).sum()),
                reserve_shared_capacity=int(np.sum((np.abs(q.reserve_flow)>tol) &
                    (np.abs(np.abs(q.flow)+np.abs(q.reserve_flow)-np.asarray([l[2] for l in g.lines])[:,None])<=tol))))

