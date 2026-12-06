"""Factorial contrasts on hard commitment edits around a multicycle anchor.

Same candidate quadrants (00, 10, 01, 11), training rows, features and replay
budget in both arms. Only the supervision for 11 differs: real vs additive.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .coupled_anticipatory import flex_controls, neutral
from .coupled_grid import commitment, slices, validate, widths
from .coupled_multicycle import options_plan
from .coupled_network_merit import reserve_controls
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid, metrics
from .coupled_reserve_headroom import stress_profiles, transfer_grid

KEYS=("cost","reserve","backup")
SCALE=np.array([1800.,8.,8.])


def move(state,a,b,sign,cap,up,down,scale=1.):
    """Add a feasible signed inventory pulse; retain both endpoints."""
    ff=np.diff(state)
    if a>=b:
        return state.copy()
    if sign>0:
        q=min(cap-state[a+1:b+1].max(),up[a]-ff[a],down[b]+ff[b])
    else:
        q=min(state[a+1:b+1].min(),up[b]-ff[b],down[a]+ff[a])
    out=state.copy()
    out[a+1:b+1]+=sign*max(0.,q)*scale
    return out


def edit_candidates(g,x,q,z):
    i=2*z+1
    old=q.on[i].astype(bool)
    arr=np.r_[False,old,False]
    edges=np.flatnonzero(arr[1:]!=arr[:-1]).reshape(-1,2)
    retires=[]
    starts=[]
    service=q.backup[z]+q.reserve_shortfall[z]
    for a,b in edges:
        b=int(b);a=int(a)
        for l,r in [(a,b)]+[(a,k) for k in range(a+1,b)]+[(k,b) for k in range(a+1,b)]:
            if r-l>9:
                continue
            check=q.on.copy()
            check[i,l:r]=0
            if np.array_equal(commitment(g,check),check):
                merit=(g.plants[i].online+4-.33*q.p[i,l:r]-.4*service[l:r]).sum()
                retires.append((float(merit),l,r,check,-1))
    m=g.plants[i].min_on
    for a in range(x.T-m+1):
        for span in (m,m+2):
            b=a+span
            if b>x.T or np.any(old[a:b]):
                continue
            check=q.on.copy()
            check[i,a:b]=1
            if np.array_equal(commitment(g,check),check):
                merit=(5*q.backup[z,a:b]+2*q.reserve_shortfall[z,a:b]).sum()+.01*x.demand[z,a:b].sum()
                starts.append((float(merit),a,b,check,1))
    return sorted(retires,key=lambda a:(-a[0],a[1],a[2]))[:3]+sorted(starts,key=lambda a:(-a[0],a[1],a[2]))[:2]


def quantities(g,x,q,prices,z,a,b,direction):
    # Removing a peaker: shed local net load in the window and repay afterwards.
    # Adding a peaker: test the same or reverse flex direction, with exact cost
    # rather than assuming complementarity in either case.
    p=q.soc[z]
    h=q.debt[z]
    t=x.T
    i=2*z+1
    net=x.demand[z]-x.renewable[z]
    press=4*q.backup[z]+2*q.reserve_shortfall[z]+.07*net
    inside=sorted(range(a,b),key=lambda k:(-(press[k]+.2*q.p[i,k]),k))[:3]
    outside=sorted([k for k in range(t) if not a<=k<b],key=lambda k:(prices[z,k],k))
    ups=np.full(t,g.battery_power*g.eta)
    downs=np.full(t,g.battery_power/g.eta)
    drup=np.minimum(g.dr_cap,.3*x.demand[z])
    drdown=np.full(t,g.dr_recovery)
    for k in inside:
        for j in outside[:8]:
            l,r=sorted((k,j))
            sign=1 if j<k else -1
            if direction<0:
                sign=-sign
            p=move(p,l,r,sign,g.battery_energy,ups,downs,.8)
        # Nonnegative debt: prefer later recovery when deferring in-window,
        # or earlier deferral if consuming in-window after an activation.
        matches=[j for j in outside if (j>k if direction>0 else j<k)]
        for j in matches[:5]:
            l,r=sorted((k,j))
            h=move(h,l,r,1,g.dr_backlog,drup,drdown,.8)
    return p,h


def schedule(g,x,ref,bits,soc,debt):
    sl=slices(g,x.T)
    ctl=np.full(widths(g,x)[1],.5)
    ctl[sl[1]]=1.
    ctl[sl[4]]=(.5+.5*ref.flow/np.asarray([l[2] for l in g.lines])[:,None]).ravel()
    q=reserve_controls(g,x,bits.ravel(),flex_controls(g,x,ctl,soc,debt))
    if not (validate(g,x,q) and np.array_equal(q.on,bits) and np.allclose(q.soc,soc,atol=1e-7)
            and np.allclose(q.debt,debt,atol=1e-7) and np.allclose(q.flow,ref.flow,atol=1e-7)):
        raise RuntimeError("Physical verification failed")
    return q


def vector(g,x,q):
    d=metrics(g,x,q)
    return np.array([d[k] for k in KEYS])


def bank(g,x):
    ctx=neutral(g,x)
    q=options_plan(g,x,ctx,(1,8,1.),fixed_anchor_commitment=True)
    price=ctx[3]
    features=[]; actions=[]
    for z in range(g.zones):
        for merit,a,b,bits,sg in edit_candidates(g,x,q,z):
            for d in (1,-1):
                if sg<0 and d<0:
                    continue
                new_soc,new_debt=quantities(g,x,q,price,z,a,b,d)
                ds=np.diff(new_soc-q.soc[z]); dh=np.diff(new_debt-q.debt[z])
                if max(np.abs(ds).max(),np.abs(dh).max())<1.e-7:
                    continue
                f=[sg,d,(b-a)/x.T,a/x.T,b/x.T,z/max(1,g.zones-1),
                   price[z,a:b].mean()/150,price[z].std()/75,
                   g.plants[2*z+1].fuel/150,g.plants[2*z+1].capacity/50,
                   q.backup[z,a:b].sum()/30,q.reserve_shortfall[z,a:b].sum()/30,
                   q.p[2*z+1,a:b].mean()/35,q.p[2*z,a:b].mean()/50,
                   q.p[2*z+1].sum()/500,
                   q.soc[z,a]/g.battery_energy,q.debt[z,a]/g.dr_backlog,
                   x.demand[z,a:b].mean()/80,x.renewable[z,a:b].mean()/55,
                   ds[a:b].sum()/20,dh[a:b].sum()/20,np.abs(ds).sum()/55,np.abs(dh).sum()/55,
                   np.mean((x.demand-x.renewable)[:,a:b])/70,
                   (b==x.T),(a==0),merit/400]
                ss=q.soc.copy(); h=q.debt.copy()
                ss[z]=new_soc; h[z]=new_debt
                features.append(f)
                actions.append((bits,ss,h))
    return q,np.asarray(features),actions


def measurements(g,x):
    q,f,acts=bank(g,x)
    baseline=vector(g,x,q)
    truth=[]
    for bits,ss,h in acts:
        y10=vector(g,x,schedule(g,x,q,bits,q.soc,q.debt))
        y01=vector(g,x,schedule(g,x,q,q.on,ss,h))
        y11=vector(g,x,schedule(g,x,q,bits,ss,h))
        truth.append(np.stack([y10,y01,y11])-baseline)
    if not len(truth):
        raise RuntimeError("Empty factorial bank")
    return x,q,f,acts,baseline,np.stack(truth)


def embed(w,mu,sd,features):
    k=(features-mu)/sd
    return np.c_[np.ones(len(k)),k,np.tanh(k@w)]


def fit(rows,seed):
    xx=np.concatenate([r[2] for r in rows])
    yy=np.concatenate([r[5] for r in rows])/SCALE
    mu=xx.mean(0); sd=np.maximum(xx.std(0),.08)
    w=np.random.default_rng(seed+191).normal(0.,.75/np.sqrt(len(mu)),(len(mu),48))
    ff=embed(w,mu,sd,xx)
    factor=np.eye(ff.shape[1])*10.
    factor[0,0]=.0001
    b=np.linalg.solve(ff.T@ff+factor,ff.T@yy.reshape(len(ff),-1))
    def predict(x,kind):
        values=(embed(w,mu,sd,x)@b).reshape(len(x),3,3)*SCALE
        if kind=="additive":
            values[:,2]=values[:,0]+values[:,1]
        elif kind=="separate_exact":
            values[:,2]=1.e15
        return values
    return predict


def choose(values,margin):
    if margin is None:
        return -1,-1
    cm,rm,bm=margin
    valid=(values[:,:,0]<-cm)&(values[:,:,1]<=rm)&(values[:,:,2]<=bm)
    if not valid.any():
        return -1,-1
    return np.unravel_index(np.argmin(np.where(valid,values[:,:,0],np.inf)),valid.shape)


def score(row,ij,guard):
    i,j=ij
    if i<0:
        return np.zeros(3)
    y=row[5][i,j]
    if guard and (y[0]>-1e-7 or (y[1:]>1e-7).any()):
        return np.zeros(3)
    return y


def replay(g,row,ij):
    i,j=ij
    if i<0:
        return np.zeros(3)
    x,q,_,acts,base,y=row
    bits,s,h=acts[i]
    if j==0:
        s,h=q.soc,q.debt
    elif j==1:
        bits=q.on
    result=vector(g,x,schedule(g,x,q,bits,s,h))-base
    np.testing.assert_allclose(result,y[i,j],atol=1e-7,rtol=0.)
    return result


def tune(rows,preds,guard):
    prefs=[(c,r,b) for c in (0.,100.,300.,600.) for r in (-1.,-.25,0.,.25,1.)
           for b in (-1.,-.25,0.,.25,1.)]+[None]
    def loss(p):
        s=np.mean([score(row,choose(f,p),guard) for row,f in zip(rows,preds,strict=True)],0)
        return bool(np.any(s[1:]>1e-7)),s[0]
    return min(prefs,key=loss)


def evaluate(g,rows,model,config,guard,seed):
    kinds=tuple(config)
    stats=[]
    for row in rows:
        obs={}
        for kind,threshold in config.items():
            i,j=choose(model(row[2],kind),threshold)
            s=replay(g,row,(i,j))
            accepted=(j>=0) and (not guard or (s[0]<-1e-7 and np.all(s[1:]<=1e-7)))
            obs[kind]=dict(delta=(s if accepted else np.zeros(3)).tolist(),
                           proposed=int(j),accepted=bool(accepted))
        y=row[5]; add=y[:,0]+y[:,1]
        c=np.min(np.where((y[:,:,1:]<=1e-7).all(2),y[:,:,0],0.))
        stats.append(dict(id=row[0].id,base=row[4].tolist(),budget=1+3*len(y),**obs,
                          interaction=(y[:,2]-add).tolist(),oracle=float(min(0.,c)),
                          strict_combo=bool(np.any((y[:,2,0]<-1.)&(y[:,:2,0]>=-1e-7).all(1)&
                                                  (y[:,2,1:]<=1e-7).all(1)))))
    matrix={k:np.asarray([r[k]["delta"] for r in stats]) for k in kinds}
    delta=matrix["joint"]-matrix["additive"]
    rng=np.random.default_rng(seed+713)
    boot=delta[rng.integers(0,len(rows),(5000,len(rows)))].mean(1)
    return dict(n=len(rows),baseline=np.mean([r["base"] for r in stats],0).tolist(),
                means={k:m.mean(0).tolist() for k,m in matrix.items()},
                treatment=delta.mean(0).tolist(),
                ci95=np.quantile(boot,[.025,.975],axis=0).T.tolist(),
                counts={k:[sum(r[k]["proposed"]==j for r in stats) for j in (-1,0,1,2)]
                        for k in kinds},
                accepted={k:sum(r[k]["accepted"] for r in stats) for k in kinds},
                mean_factorial_replays=np.mean([r["budget"] for r in stats]),
                strict_days=sum(r["strict_combo"] for r in stats),
                oracle=np.mean([r["oracle"] for r in stats]),days=stats)


def run(seed,out,ntrain,nval,ntest,transfer):
    out.mkdir(parents=True,exist_ok=False)
    g=grid()
    tr,va,te,ts=np.random.SeedSequence(seed).spawn(4)
    def rows(g,x,label):
        r=[measurements(g,i) for i in x]
        print(label,len(r),flush=True)
        return r
    train=rows(g,scenarios(3,24,ntrain,tr,"train"),"train")
    val=rows(g,scenarios(3,24,nval,va,"val"),"val")
    test=rows(g,scenarios(3,24,ntest,te,"test"),"test")
    if transfer:
        gt=transfer_grid(5)
        stress=rows(gt,stress_profiles(gt,ntest,ts),"stress")
    model=fit(train,seed)
    names=("joint","additive","separate_exact")
    preds={k:[model(row[2],k) for row in val] for k in names}
    result=dict(seed=seed,ntrain=ntrain,nval=nval,
                train_replays=int(sum(1+3*len(r[5]) for r in train)),
                metric_order=KEYS)
    for kind,guard in [("unguarded",False),("guarded",True)]:
        config={k:tune(val,preds[k],guard) for k in names}
        result[kind]=dict(config=config,test=evaluate(g,test,model,config,guard,seed))
        if transfer:
            result[kind]["transfer"]=evaluate(gt,stress,model,config,guard,seed+1)
    (out/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:({i:({j:v for j,v in o.items() if j!="days"}
                              if i in ("test","transfer") else o) for i,o in v.items()}
                          if k in ("unguarded","guarded") else v) for k,v in result.items()}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--train",type=int,default=128)
    p.add_argument("--val",type=int,default=40)
    p.add_argument("--test",type=int,default=64)
    p.add_argument("--transfer",action="store_true")
    a=p.parse_args()
    run(a.seed,a.out,a.train,a.val,a.test,a.transfer)

