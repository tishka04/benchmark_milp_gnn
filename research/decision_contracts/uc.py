"""Single-node unit commitment. Independent LP recourse and MILP reference."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


@dataclass(frozen=True)
class Unit:
    capacity: float
    variable: float
    online: float
    startup: float


@dataclass(frozen=True)
class Scenario:
    id: str
    demand: tuple[float, ...]
    renewable: tuple[float, ...]
    price: tuple[float, ...]
    family: str = ""

    def __post_init__(self):
        if not len(self.demand) or len(self.demand) != len(self.renewable) or len(self.demand) != len(self.price):
            raise ValueError("Demand, renewable and price must cover the same nonempty horizon")
        z = self.features()
        if not np.all(np.isfinite(z)) or np.any(z < 0):
            raise ValueError("Scenario data must be finite and nonnegative")

    @property
    def T(self):
        return len(self.demand)

    def features(self):
        return np.asarray((*self.demand, *self.renewable, *self.price), dtype=float)


@dataclass(frozen=True)
class Witness:
    schedule: tuple[int, ...]
    production: tuple[tuple[float, ...], ...]
    imports: tuple[float, ...]
    emergency: tuple[float, ...]
    renewable: tuple[float, ...]
    startups: tuple[tuple[int, ...], ...]
    cost: float


@dataclass(frozen=True)
class Reference:
    certified: bool
    objective: float | None
    lower_bound: float | None
    gap: float | None
    schedule: tuple[int, ...] | None


@dataclass(frozen=True)
class Problem:
    units: tuple[Unit, ...] = (Unit(50,40,80,700), Unit(40,95,10,80))
    imports: float = 30
    emergency: float = 100
    emergency_price: float = 300

    def matrices(self, x):
        t = x.T
        g = len(self.units)
        A = np.tile(np.eye(t), (1,g+3))
        c = np.r_[np.repeat([u.variable for u in self.units],t), x.price,
                  np.repeat(self.emergency_price,t), np.zeros(t)]
        top = np.r_[np.repeat([u.capacity for u in self.units],t),
                    np.repeat(self.imports,t),np.repeat(self.emergency,t),x.renewable]
        return A,c,top

    def evaluate_schedule(self, x, schedule):
        schedule = tuple(schedule)
        if len(schedule) != len(self.units)*x.T or any(b not in (0,1) for b in schedule):
            raise ValueError("Expected group-major binary schedule")
        t = x.T
        n = len(schedule)
        u = np.asarray(schedule,dtype=int).reshape(-1,t)
        v = np.maximum(0,np.diff(u,axis=1,prepend=0))
        A,c,top = self.matrices(x)
        top[:n] *= u.ravel()
        res = linprog(c,A_eq=A,b_eq=x.demand,bounds=np.c_[np.zeros(len(top)),top],method="highs")
        if not res.success or res.x is None:
            raise RuntimeError(f"Fixed-schedule dispatch failure: {res.message}")
        y = res.x
        cost = float(res.fun + sum(q.online*np.sum(u[j])+q.startup*np.sum(v[j])
                                   for j,q in enumerate(self.units)))
        witness = Witness(schedule,tuple(map(tuple,y[:n].reshape(-1,t))),
                          tuple(y[n:n+t]),tuple(y[n+t:n+2*t]),tuple(y[n+2*t:]),
                          tuple(map(tuple,v)),cost)
        if not self.validate(x,witness):
            raise RuntimeError("Dispatch returned an invalid witness")
        return witness

    def validate(self,x,w,tol=1e-6):
        t=x.T
        n=len(self.units)*t
        if len(w.schedule)!=n or any(b not in (0,1) for b in w.schedule):
            return False
        u=np.asarray(w.schedule).reshape(-1,t)
        v=np.maximum(0,np.diff(u,axis=1,prepend=0))
        A,c,top=self.matrices(x)
        top[:n]*=u.ravel()
        y=np.r_[np.asarray(w.production).ravel(),w.imports,w.emergency,w.renewable]
        fixed=sum(q.online*np.sum(u[j])+q.startup*np.sum(v[j]) for j,q in enumerate(self.units))
        return (y.shape==top.shape and np.all(np.isfinite(y)) and
                np.all(y>=-tol) and np.all(y<=top+tol) and
                np.max(np.abs(A@y-x.demand))<=tol and np.array_equal(v,w.startups)
                and abs(float(c@y+fixed)-w.cost)<=tol)

    def solve_reference(self,x,time_limit=None):
        t=x.T
        n=t*len(self.units)
        A,c,top=self.matrices(x)
        cost=np.r_[np.repeat([g.online for g in self.units],t),
                   np.repeat([g.startup for g in self.units],t),c]
        rows=list(np.c_[np.zeros((t,2*n)),A])
        lo=list(x.demand)
        hi=list(x.demand)
        for i in range(n):
            def row(items, upper):
                v=np.zeros(len(cost))
                for j,val in items:
                    v[j]=val
                rows.append(v)
                lo.append(-np.inf)
                hi.append(upper)
            prev=[(i-1,-1)] if i%t else []
            row([(i,-top[i]),(2*n+i,1)],0)
            row([(i,1),(n+i,-1),*prev],0)
            row([(i,-1),(n+i,1)],0)
            row([(n+i,1)]+([(i-1,1)] if prev else []),1)
        options={"mip_rel_gap":0.0}
        if time_limit is not None:
            options["time_limit"]=time_limit
        res=milp(cost,integrality=[1]*n+[0]*(len(cost)-n),
                 bounds=Bounds(0,np.r_[np.ones(2*n),top]),
                 constraints=LinearConstraint(np.asarray(rows),lo,hi),options=options)
        get=lambda k: res.get(k,None)
        b=None if res.x is None else tuple(int(round(u)) for u in res.x[:n])
        if b is not None and not np.isclose(self.evaluate_schedule(x,b).cost,res.fun,rtol=1e-8,atol=1e-6):
            raise RuntimeError("Reference objective mismatch")
        return Reference(bool(res.success and res.status==0),get("fun"),get("mip_dual_bound"),get("mip_gap"),b)


def two_periods():
    return Problem((Unit(1,20,0,100),), imports=1), Scenario("micro",(1,1),(0,0),(80,80))

