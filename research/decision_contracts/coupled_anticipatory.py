"""Matched information benchmark: full-day rule versus learned rule selection."""
import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import numpy as np

from .coupled_grid import slices, validate
from .coupled_network_merit import dispatch_controls, reserve_controls
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid, metrics, reference_commands


# Same arithmetic menu for every arm. Last two choices are an advance
# in fast-unit starts and a fixed fraction of capacity available for energy.
TEMPLATES=tuple(product((0.,.55,1.),(0.,.6,1.),(0,1),(.90,1.)))
NEUTRAL=TEMPLATES.index((0.,0.,0,1.))
KEYS=("cost","reserve","backup","battery","demand_response","commitment","flow")


def neutral(g,x):
    bits=reference_commands(g,x)
    a,_=dispatch_controls(g,x,bits)
    q=reserve_controls(g,x,bits,a)
    prices=25.+1.15*(x.demand-x.renewable)
    for i,pl in enumerate(g.plants):
        active=q.p[i]>1e-5
        prices[pl.zone,active]=np.maximum(prices[pl.zone,active],pl.fuel)
    prices+=np.minimum(q.backup,10.)*19.+np.minimum(q.reserve_shortfall,8.)*8.
    prices=np.where(q.spill>1e-5,0.,prices)
    return bits,a,q,prices


def cycle_states(g,x,prices,battery,dr):
    """Choose one complete storage and one defer/recover cycle per zone."""
    ss=np.repeat(x.start_soc[:,None],x.T+1,axis=1)
    debt=np.zeros_like(ss)
    for z in range(g.zones):
        # Search pairs in a fixed, day-ahead price proxy, not by solving or
        # rescoring full candidate schedules. The chosen amounts are explicit.
        best=(0.,0,1,0.,0.)
        best_dr=(0.,0,1,0.)
        for t in range(x.T-1):
            for h in range(t+1,x.T):
                spread=prices[z,h]*g.eta**2-prices[z,t]
                reverse=prices[z,t]*g.eta**2-prices[z,h]
                add=battery*min(g.battery_energy-x.start_soc[z],g.battery_power*g.eta,
                                g.battery_power/g.eta)
                take=battery*min(x.start_soc[z],g.battery_power*g.eta,g.battery_power/g.eta)
                score=spread*add/g.eta
                rr=reverse*take/g.eta
                if score>best[0]+1e-8:
                    best=(score,t,h,add,0.)
                if rr>best[0]+1e-8:
                    best=(rr,t,h,0.,take)
                vol=dr*min(g.dr_cap,.3*x.demand[z,t],g.dr_recovery,g.dr_backlog)
                sd=(prices[z,t]-prices[z,h]-g.dr_price)*vol
                if sd>best_dr[0]+1e-8:
                    best_dr=(sd,t,h,vol)
        _,t,h,add,take=best
        ss[z,t+1:h+1]+=add-take
        _,t,h,vol=best_dr
        debt[z,t+1:h+1]+=vol
    return ss,debt


def invert(lo,hi,mid,v):
    """Inverse of centered for a physically attainable target."""
    mid=np.clip(mid,lo,hi)
    den=np.where(v>=mid,hi-mid,mid-lo)
    n=np.divide(v-mid,den,out=np.zeros_like(v),where=den>1e-9)
    return .5+.5*np.clip(n,-1.,1.)


def flex_controls(g,x,a,ss,debt):
    sl=slices(g,x.T)
    for h in range(x.T-1):
        left=x.T-h-1
        e=ss[:,h]
        lo=np.maximum.reduce([np.zeros(g.zones),e-g.battery_power/g.eta,
                              x.start_soc-left*g.eta*g.battery_power])
        hi=np.minimum.reduce([np.full(g.zones,g.battery_energy),e+g.eta*g.battery_power,
                              x.start_soc+left*g.battery_power/g.eta])
        a[sl[2]].reshape(g.zones,x.T)[:,h]=invert(lo,hi,e,ss[:,h+1])
        b=debt[:,h]
        dlo=np.maximum(0.,b-g.dr_recovery)
        dhi=np.minimum(np.minimum(b+np.minimum(g.dr_cap,.30*x.demand[:,h]),g.dr_backlog),
                       left*g.dr_recovery)
        a[sl[3]].reshape(g.zones,x.T)[:,h]=invert(dlo,dhi,b,debt[:,h+1])
    return a


def scheduled(g,x,ctx,template,*,with_controls=False):
    b,a0,q0,prices=ctx
    if template==TEMPLATES[NEUTRAL]:
        return (b,a0,q0) if with_controls else q0
    battery,dr,advance,cap=template
    ss,debt=cycle_states(g,x,prices,battery,dr)
    diff=np.diff(ss,axis=1)
    net=x.demand+np.maximum(diff,0.)/g.eta+np.minimum(diff,0.)*g.eta-np.diff(debt,axis=1)
    bits=reference_commands(g,replace(x,demand=np.maximum(net,0.)))
    commands=bits.reshape(len(g.plants),x.T)
    if advance:
        for i,unit in enumerate(g.plants):
            if i%2==1:
                commands[i,:-1]|=commands[i,1:].copy()
    a,_=dispatch_controls(g,replace(x,demand=net),bits,usable=cap)
    a=flex_controls(g,x,a,ss,debt)
    q=reserve_controls(g,x,bits,a)
    if (not validate(g,x,q) or not np.allclose(q.soc,ss,atol=1e-7)
            or not np.allclose(q.debt,debt,atol=1e-7)):
        raise RuntimeError("Day-ahead plan or flex trajectory did not verify")
    return (bits,a,q) if with_controls else q


def data(g,profiles,ss):
    rows=[]
    inputs=[]
    hold=[]
    stress=np.random.default_rng(ss)
    for x in profiles:
        ctx=neutral(g,x)
        q=ctx[2]
        inputs.append(np.r_[x.features(),q.backup.ravel(),q.reserve_shortfall.ravel()])
        vals=[]
        for t in TEMPLATES:
            row=metrics(g,x,scheduled(g,x,ctx,t))
            vals.append([row[k] for k in KEYS])
        rows.append(vals)
        hold.append((x,ctx))
    return np.array(inputs),np.array(rows),hold


def standardized(X,Z):
    mu=X.mean(0)
    std=np.maximum(X.std(0),.1)
    return ((M-mu)/std for M in (X,Z))


def fit(X,Y,targets,W):
    """Fixed random hidden features, output bank fit by explicit descent."""
    F=np.c_[np.tanh(X@W),np.ones(len(X))]
    center=Y.mean(0)
    scale=np.array([2500.,10.,15.])
    V=((Y-center)/scale).reshape(len(X),-1)
    B=np.zeros((F.shape[1],V.shape[1]))
    L=np.sum(F**2)/len(X)+.18
    for _ in range(500):
        B-=(F.T@(F@B-V)/len(X)+.18*B)/L
    P=np.c_[np.tanh(targets@W),np.ones(len(targets))]@B
    return P.reshape(len(targets),*Y.shape[1:])*scale+center


def choose(P,ref,cm,rm,bm):
    n=len(P)
    d=P-P[:,ref:ref+1]
    accept=(d[:,:,0]<=-cm)&(d[:,:,1]<=rm)&(d[:,:,2]<=bm)
    accept[:,ref]=True
    return np.argmin(np.where(accept,P[:,:,0],np.inf),axis=1)


def run(out,seed,ntrain,nval,ntest):
    out.mkdir(parents=True,exist_ok=False)
    g=grid()
    tr,va,te=np.random.SeedSequence(seed).spawn(3)
    train=scenarios(3,24,ntrain,tr,"train")
    val=scenarios(3,24,nval,va,"val")
    test=scenarios(3,24,ntest,te,"test")
    X,Y,_=data(g,train,tr)
    V,J,_=data(g,val,va)
    T,K,test_raw=data(g,test,te)
    # Select one strong rule globally on the training set, not per test day.
    # Every template still determines its hours and MW from that day's forecast.
    avg=Y.mean(0)
    permissible=(avg[:,1]<=avg[NEUTRAL,1]+1e-8)&(avg[:,2]<=avg[NEUTRAL,2]+1e-8)
    ref=int(np.argmin(np.where(permissible,avg[:,0],np.inf)))
    Z,Q=standardized(X,np.concatenate((V,T)))
    W=np.random.default_rng(591).normal(0.,.8/np.sqrt(Z.shape[1]),(Z.shape[1],64))
    pred=fit(Z,Y[:,:,:3],Q,W)
    Pv,Pt=pred[:nval],pred[nval:]
    cfg=[]
    p0=J[:,ref,:]
    for cm,rm,bm in product((0.,100.,250.,500.,1000.,2000.,1.e9),(-2.,-1.,-.25,0.,.25),(-2.,-1.,0.,1.)):
        selected=choose(Pv,ref,cm,rm,bm)
        dd=(J[np.arange(nval),selected,:]-p0).mean(0)
        if dd[1]<=1e-8 and dd[2]<=1e-8:
            cfg.append((dd[0],cm,rm,bm))
    _,cm,rm,bm=min(cfg)
    picked=choose(Pt,ref,cm,rm,bm)
    unchecked=Pt[:,:,0].argmin(1)
    ix=np.arange(ntest)
    base=K[:,ref,:]
    admissible=(K[:,:,1]<=base[:,None,1]+1e-8)&(K[:,:,2]<=base[:,None,2]+1e-8)
    oracle=np.argmin(np.where(admissible,K[:,:,0],np.inf),axis=1)
    arms=dict(reactive=K[:,NEUTRAL,:],anticipatory=base,learned=K[ix,picked,:],
              learned_cost_only=K[ix,unchecked,:],menu_ceiling=K[ix,oracle,:])
    # At inference the neural selector executes only the chosen template.
    for j,(x,ctx) in enumerate(test_raw):
        q=scheduled(g,x,ctx,TEMPLATES[picked[j]])
        mm=metrics(g,x,q)
        if not np.allclose([mm[k] for k in KEYS],arms["learned"][j],rtol=0.,atol=1e-7):
            raise RuntimeError("Wrong single-template replay")
    record=dict(seed=seed,train=ntrain,val=nval,test=ntest,templates=len(TEMPLATES),
                static_rule=TEMPLATES[ref],guard=[cm,rm,bm],switches=int(np.sum(picked!=ref)),
                means={n:dict(zip(KEYS,np.mean(rows,0).tolist())) for n,rows in arms.items()},
                days=[dict(id=x.id,selected=TEMPLATES[picked[j]],**{n:dict(zip(KEYS,rows[j].tolist()))
                      for n,rows in arms.items()}) for j,x in enumerate(test)])
    (out/"summary.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in record.items() if k!="days"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--train",type=int,default=80)
    p.add_argument("--val",type=int,default=32)
    p.add_argument("--test",type=int,default=40)
    a=p.parse_args()
    run(a.out,a.seed,a.train,a.val,a.test)

