"""Offline representability audit: invert a physical plan without fitting any net."""
import json
from pathlib import Path
import numpy as np
import torch

from .coupled_five_percent_frozen import roll_grids,lull
from .coupled_coverage_benchmark import case,prep,vec,Plan,forward,widths
from .coupled_anticipatory import flex_controls
from .coupled_compiled_baseline import parameters
from .coupled_grid import operating_cost,reserve_headroom,slices,validate
from .coupled_reference import solve_reference
from .coupled_reserve_decoder import deliver

def invert(g,x,q):
    t=x.T
    sl=slices(g,t)
    a=flex_controls(g,x,np.full(widths(g,x)[1],.5),q.soc,q.debt)
    a[sl[1]]=np.divide(q.renewable,x.renewable,out=np.zeros_like(q.renewable),where=x.renewable>1e-10).ravel()
    f=q.flow[0]
    c=g.lines[0][2]
    a[sl[4]]=.5+.5*f/c
    p=q.p
    used=q.renewable
    net=x.demand-q.deferred+q.recovered+q.charge-q.discharge+np.stack([f,-f])-used
    u=np.array([v.up for v in g.plants])
    v=np.array([v.down for v in g.plants])
    cap=np.array([v.capacity for v in g.plants])
    reach=np.full(4,t+100,dtype=float)
    env=np.zeros_like(p)
    for h in range(t-1,-1,-1):
        reach=np.where(q.on[:,h],reach+1,0.)
        env[:,h]=np.minimum(cap,reach*v)
    th=a[sl[0]].reshape(4,t)
    inaccessible=0
    for h in range(t):
        prev=p[:,h-1] if h else np.zeros(4)
        lo=np.maximum(0.,prev-v)
        hi=np.maximum(lo,np.minimum(prev+u,env[:,h]))
        for z in range(2):
            i=2*z
            s=slice(i,i+2)
            total=p[s,h].sum()
            low=lo[s].sum();high=hi[s].sum()
            mid=np.clip(net[z,h],low,high)
            frac=2.*(total-mid)/(high-low) if high-low>1.e-10 else 0.
            inaccessible+=int(abs(frac)>1.+1.e-7)
            th[i,h]=.5+.5*np.arctanh(np.clip(frac,-1.+1.e-10,1.-1.e-10))
            liml=max(lo[i],total-hi[i+1]); limh=min(hi[i],total-lo[i+1])
            th[i+1,h]=(p[i,h]-liml)/(limh-liml) if limh-liml>1.e-10 else .5
    rr=q.reserve
    caps=reserve_headroom(g,q.on,q.p)
    sumc=caps.reshape(2,2,t).sum(1)
    rf=q.reserve_flow[0]
    room=np.maximum(0.,c-np.abs(f))
    denom=np.minimum(room,np.where(rf>=0,sumc[0],sumc[1]))
    a[sl[6]]=.5+.5*np.divide(rf,denom,out=np.zeros_like(rf),where=denom>1.e-10)
    r=a[sl[5]].reshape(4,t)
    for z in range(2):
        i=2*z
        transfer=rf if z==0 else -rf
        floor=transfer.clip(min=0)
        high=sumc[z]
        mid=np.minimum(high,np.maximum(floor,x.demand[z]*g.reserve_fraction+transfer))
        total=rr[i]+rr[i+1]
        delta=total-mid
        den=np.where(delta>=0,high-mid,mid-floor)
        r[i]=.5+.5*np.divide(delta,den,out=np.zeros_like(den),where=den>1.e-10)
        low0=np.maximum(0.,total-caps[i+1])
        hi0=np.minimum(caps[i],total)
        r[i+1]=np.divide(rr[i]-low0,hi0-low0,out=np.full(t,.5),where=hi0-low0>1.e-10)
    return 2*q.on.ravel().astype(float)-1., a, inaccessible

def launch(root):
    torch.set_num_threads(1)
    g=case(); new=roll_grids(g)
    rows=[]
    for i,(seed,model) in enumerate(((7738269,127934),(6369133,118837))):
        ck=torch.load(root/f"five_percent_polish_{model}.pt",weights_only=False)
        for tag,gg,xs in [("severe",new[i],tuple(lull(seed+6001,16,False))),
                           ("compound",new[1-i],tuple(lull(seed+6002,16,True)))]:
            (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":ck["models"]["replay"]}))
            av=vec(gg).astype(float)
            for x in xs:
                q=Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))
                ref=solve_reference(gg,x,time_limit=3.,mip_rel_gap=1e-8)
                assert ref.status==0
                exc=solve_reference(gg,x,fixed_on=q.on,time_limit=3.,mip_rel_gap=1e-8,backup_first=True,
                    reserve_cap=min(q.reserve_shortfall.sum(),ref.plan.reserve_shortfall.sum())+1.e-7,cost_cap=1.05*ref.lower+1.e-7)
                if exc.plan is None:
                    rows.append(dict(seed=seed,regime=tag,id=x.id,none=True))
                    continue
                b,a,blocked=invert(gg,x,exc.plan)
                z=Plan(*deliver(x.demand,x.renewable,x.start_soc,*parameters(gg),b,a,True))
                assert validate(gg,x,z)
                rows.append(dict(seed=seed,regime=tag,id=x.id,unreachable=int(blocked),
                    p_error=float(np.max(abs(z.p-exc.plan.p))),
                    cost=int(round(operating_cost(gg,z)-operating_cost(gg,exc.plan))),
                    reserve=float(z.reserve_shortfall.sum()-exc.plan.reserve_shortfall.sum()),
                    backup=float(z.backup.sum()-exc.plan.backup.sum())))
            (root/"v6_decoder_representability.json").write_text(json.dumps(rows,indent=2))
    t=[r for r in rows if "none" not in r]
    print(dict(n=len(rows),unreachable=sum(r["unreachable"]>0 for r in t),
               p_max=max(r["p_error"] for r in t),backup_abs_mean=np.mean([abs(r["backup"]) for r in t]),
               reserve_abs_mean=np.mean([abs(r["reserve"]) for r in t])),flush=True)

if __name__=="__main__":
    launch(Path(__file__).parent/"results")

