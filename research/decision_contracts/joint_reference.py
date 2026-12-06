"""Independent exact mixed-integer reference; benchmark only."""
import numpy as np

from .joint_dispatch import Plan, evaluate
from .uc import Reference


def reference(grid,x,start,time_limit=None,return_plan=False):
    from scipy.optimize import Bounds, LinearConstraint, milp
    p,b=grid.thermal,grid.battery
    t=x.T
    g=len(p.units)
    n=g*t
    _,c,cap=p.matrices(x)
    cont=len(c)
    ch,dis,soc,z=2*n+cont,2*n+cont+t,2*n+cont+2*t,2*n+cont+3*t
    cost=np.r_[np.repeat([q.online for q in p.units],t),
               np.repeat([q.startup for q in p.units],t),c,np.zeros(4*t)]
    lower=np.zeros(len(cost))
    upper=np.r_[np.ones(2*n),cap,np.repeat(b.power,2*t),np.repeat(b.capacity,t),np.ones(t)]
    lower[soc+t-1]=upper[soc+t-1]=start
    rows,lo,hi=[],[],[]
    def row(coeffs,l=-np.inf,h=0.):
        a=np.zeros(len(cost))
        for j,v in coeffs:
            a[j]+=v
        rows.append(a); lo.append(l); hi.append(h)
    for k in range(t):
        row([(2*n+j*t+k,1.) for j in range(g+3)]+[(ch+k,-1.),(dis+k,1.)],
            x.demand[k],x.demand[k])
        a=[(soc+k,1.),(ch+k,-b.efficiency),(dis+k,1./b.efficiency)]
        if k:
            a.append((soc+k-1,-1.))
        val=0. if k else start
        row(a,val,val)
        row([(ch+k,1.),(z+k,-b.power)])
        row([(dis+k,1.),(z+k,b.power)],h=b.power)
    for i in range(n):
        prv=[(i-1,-1.)] if i%t else []
        row([(2*n+i,1.),(i,-cap[i])])
        row([(i,1.),(n+i,-1.),*prv])
        row([(n+i,1.),(i,-1.)])
        row([(n+i,1.)]+([(i-1,1.)] if prv else []),h=1.)
    integ=np.zeros(len(cost),int)
    integ[:n]=1
    integ[z:]=1
    opts={"mip_rel_gap":0.}
    if time_limit is not None:
        opts["time_limit"]=time_limit
    r=milp(cost,integrality=integ,bounds=Bounds(lower,upper),
           constraints=LinearConstraint(np.asarray(rows),lo,hi),options=opts)
    plan=None
    schedule=None
    if r.x is not None:
        a=r.x
        raw=a[2*n:2*n+cont].reshape(g+3,t)
        schedule=tuple(map(int,np.rint(a[:n])))
        plan=Plan(np.asarray(schedule).reshape(g,t),raw[[g+2,*range(g),g,g+1]],
                  np.r_[start,a[soc:soc+t]],a[ch:ch+t],a[dis:dis+t])
        valid,value=evaluate(grid,x,start,plan,tol=1e-5)
        if not valid or not np.isclose(value,r.fun,rtol=0,atol=1e-4):
            raise RuntimeError("Reference solution failed independent evaluation")
    ref=Reference(bool(r.success and r.status==0),r.get("fun"),r.get("mip_dual_bound"),
                  r.get("mip_gap"),schedule)
    return (ref,plan) if return_plan else ref

