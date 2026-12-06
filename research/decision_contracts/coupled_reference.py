"""Sparse MILP reference for the multi-zone model; evaluation only."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .coupled_grid import Plan, operating_cost, validate


@dataclass(frozen=True)
class Result:
    upper: float | None
    lower: float | None
    gap: float | None
    status: int
    plan: Plan | None


def solve_reference(g,x,time_limit=15.,*,fixed_on=None,fixed_flow=None,fixed_reserve_flow=None,fixed_soc=None,fixed_debt=None,
                    reserve_first=False, backup_cap=None, reserve_cap=None, mip_rel_gap=1e-4, fixed_p=None,
                    fixed_renewable=None, backup_first=False, cost_cap=None):
    """Solve the reference, optionally conditioning on a verified policy schedule."""
    t,z,n,l=x.T,g.zones,len(g.plants),len(g.lines)
    variables={}
    cost,lo,hi,integrality=[],[],[],[]
    def block(name,N,lower=0,upper=np.inf,c=0,integer=False):
        a=np.arange(len(cost),len(cost)+N*t).reshape(N,t)
        variables[name]=a
        for seq,v in [(cost,c),(lo,lower),(hi,upper),(integrality,int(integer))]:
            seq.extend(np.broadcast_to(v,(N,t)).ravel())
        return a
    P=[u.capacity for u in g.plants]
    plant_col=lambda s:np.asarray(s)[:,None]
    u=block("on",n,upper=1,integer=True,c=plant_col([q.online for q in g.plants]))
    v=block("start",n,upper=1,c=plant_col([q.startup for q in g.plants]))
    p=block("p",n,upper=plant_col(P),c=plant_col([q.fuel for q in g.plants]))
    ren=block("re",z,upper=x.renewable)
    f=block("flow",l,lower=-plant_col([line[2] for line in g.lines]),upper=plant_col([line[2] for line in g.lines]))
    ch=block("charge",z,upper=g.battery_power)
    ds=block("discharge",z,upper=g.battery_power)
    bm=block("bat_mode",z,upper=1,integer=True)
    sl=np.zeros((z,t)); su=np.full((z,t),g.battery_energy)
    sl[:,-1]=su[:,-1]=x.start_soc
    soc=block("soc",z,lower=sl,upper=su)
    de=block("defer",z,upper=np.minimum(g.dr_cap,.3*x.demand),c=g.dr_price)
    rc=block("recover",z,upper=g.dr_recovery)
    bu=np.full((z,t),g.dr_backlog); bu[:,-1]=0.
    debt=block("debt",z,upper=bu)
    backup=block("backup",z,upper=np.inf if backup_cap is None else backup_cap,c=g.backup_price)
    spill=block("spill",z,c=g.spill_price)
    reserve=block("reserve",n,upper=plant_col([q.up*g.reserve_window for q in g.plants]),c=g.reserve_price)
    rplus=block("reserve_forward",l,upper=plant_col([q[2] for q in g.lines]))
    rminus=block("reserve_backward",l,upper=plant_col([q[2] for q in g.lines]))
    lack=block("lack",z,c=g.reserve_shortfall_price)

    def fix(block_ids, values):
        a=np.asarray(values,dtype=float)
        if a.shape!=block_ids.shape or not np.all(np.isfinite(a)):
            raise ValueError("Invalid fixed schedule")
        for idx,value in zip(block_ids.ravel(),a.ravel()):
            if value<lo[idx]-1e-8 or value>hi[idx]+1e-8 or (integrality[idx] and value!=round(value)):
                raise ValueError("Fixed schedule outside variable bounds")
            lo[idx]=hi[idx]=float(value)
    if fixed_soc is not None:
        a=np.asarray(fixed_soc)
        if a.shape!=(z,t+1) or not np.allclose(a[:,0],x.start_soc):
            raise ValueError("Invalid fixed initial SOC")
        fix(soc,a[:,1:])
    if fixed_debt is not None:
        a=np.asarray(fixed_debt)
        if a.shape!=(z,t+1) or not np.allclose(a[:,0],0.):
            raise ValueError("Invalid fixed initial demand debt")
        fix(debt,a[:,1:])
    if fixed_p is not None:
        fix(p,fixed_p)
    if fixed_renewable is not None:
        fix(ren,fixed_renewable)
    if fixed_on is not None:
        fix(u,fixed_on)
    if fixed_flow is not None:
        fix(f,fixed_flow)
    if fixed_reserve_flow is not None:
        fix(rplus,np.maximum(np.asarray(fixed_reserve_flow),0.))
        fix(rminus,np.maximum(-np.asarray(fixed_reserve_flow),0.))

    rid,cid,entries,lb,ub=[],[],[],[],[]
    def row(coeffs,minimum=-np.inf,maximum=0.):
        i=len(lb)
        for j,c in coeffs:
            rid.append(i); cid.append(j); entries.append(c)
        lb.append(minimum); ub.append(maximum)
    def equality(coeffs,value):
        row(coeffs,value,value)
    for i,pl in enumerate(g.plants):
        for h in range(t):
            row([(p[i,h],1),(u[i,h],-pl.capacity)])
            row([(p[i,h],1),(reserve[i,h],1),(u[i,h],-pl.capacity)])
            prev=[(p[i,h-1],-1)] if h else []
            row([(p[i,h],1),*prev],maximum=pl.up)
            if h:
                row([(p[i,h-1],1),(p[i,h],-1)],maximum=pl.down)
            row([(u[i,h],1),(v[i,h],-1)]+([(u[i,h-1],-1)] if h else []))
            row([(v[i,h],1),(u[i,h],-1)])
            if h:
                row([(v[i,h],1),(u[i,h-1],1)],maximum=1.)
            if h+pl.min_on>t:
                row([(v[i,h],1)])
            else:
                row([(v[i,h],pl.min_on),*((u[i,k],-1) for k in range(h,h+pl.min_on))])
    for h in range(t):
        for j,(_,_,cap) in enumerate(g.lines):
            a=[(rplus[j,h],1),(rminus[j,h],1)]
            row(a+[(f[j,h],1)],maximum=cap)
            row(a+[(f[j,h],-1)],maximum=cap)
        for zone in range(z):
            loc=[i for i,pl in enumerate(g.plants) if pl.zone==zone]
            xpower=[(p[i,h],1) for i in loc]+[(ren[zone,h],1),(backup[zone,h],1),(spill[zone,h],-1),
                                              (ch[zone,h],-1),(ds[zone,h],1),(de[zone,h],1),(rc[zone,h],-1)]
            xres=[(reserve[i,h],1) for i in loc]+[(lack[zone,h],1)]
            exports=[(reserve[i,h],-1) for i in loc]
            for j,(a,b,_) in enumerate(g.lines):
                if a==zone:
                    xpower.append((f[j,h],-1));xres.extend([(rplus[j,h],-1),(rminus[j,h],1)])
                    exports.append((rplus[j,h],1))
                if b==zone:
                    xpower.append((f[j,h],1));xres.extend([(rplus[j,h],1),(rminus[j,h],-1)])
                    exports.append((rminus[j,h],1))
            equality(xpower,float(x.demand[zone,h]))
            row(xres,minimum=g.reserve_fraction*x.demand[zone,h],maximum=np.inf)
            row(exports)
            row([(ch[zone,h],1),(bm[zone,h],-g.battery_power)])
            row([(ds[zone,h],1),(bm[zone,h],g.battery_power)],maximum=g.battery_power)
            a=[(soc[zone,h],1),(ch[zone,h],-g.eta),(ds[zone,h],1./g.eta)]
            b=[(debt[zone,h],1),(de[zone,h],-1),(rc[zone,h],1)]
            if h:
                a.append((soc[zone,h-1],-1)); b.append((debt[zone,h-1],-1))
            equality(a,0. if h else x.start_soc[zone]); equality(b,0.)
    if reserve_cap is not None:
        row([(i,1.) for i in lack.ravel()],maximum=float(reserve_cap))
    if cost_cap is not None:
        row([(i,v) for i,v in enumerate(cost) if v!=0.],maximum=float(cost_cap))
    if backup_first and reserve_first:
        raise ValueError('Specify only one primary objective')
    A=coo_matrix((entries,(rid,cid)),shape=(len(lb),len(cost))).tocsc()
    objective=np.zeros(len(cost)) if reserve_first or backup_first else cost
    if reserve_first:
        objective[lack.ravel()]=1.
    if backup_first:
        objective[backup.ravel()]=1.
    ans=milp(objective,integrality=integrality,bounds=Bounds(lo,hi),constraints=LinearConstraint(A,lb,ub),
             options={"time_limit":time_limit,"mip_rel_gap":mip_rel_gap})
    plan=None
    if ans.x is not None:
        a=ans.x
        # Simultaneous deferral/recovery can be cancelled if they tie in cost.
        simultaneous=np.minimum(a[de],a[rc])
        plan=Plan(np.rint(a[u]).astype(int),a[p],a[ren],a[f],np.c_[x.start_soc,a[soc]],a[ch],a[ds],
                  np.c_[np.zeros(z),a[debt]],a[de]-simultaneous,a[rc]-simultaneous,
                  a[backup],a[spill],a[reserve],a[rplus]-a[rminus],a[lack])
        if not validate(g,x,plan,tol=1e-5) or abs((plan.reserve_shortfall.sum() if reserve_first else plan.backup.sum() if backup_first else operating_cost(g,plan))-ans.fun)>1e-3:
            raise RuntimeError("Independent MILP reference did not verify")
    return Result(ans.get("fun"),ans.get("mip_dual_bound"),ans.get("mip_gap"),int(ans.status),plan)


