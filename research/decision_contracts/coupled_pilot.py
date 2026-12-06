"""Factorial size/coupling smoke pilot; optimizer-free training, inference and scoring."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .coupled_grid import Profile,active_limits,decode,grid_case,operating_cost,slices,validate,widths
from .joint_contrast import matched_pool
from .joint_learning import Contract,Policy,initialize,realize


def scenarios(z,t,n,ss,name):
    rng=np.random.default_rng(ss)
    hours=np.arange(t)
    items=[]
    for i in range(n):
        d=rng.uniform(35,59,(z,1))+rng.normal(0,4,(z,t))
        ph=rng.uniform(-.08,.08)
        d+=13*np.maximum(0,np.cos(2*np.pi*(hours/t-.70+ph)))
        end=rng.integers(t//2,t-1)
        d[-1,end:min(t,end+3)]+=rng.uniform(14,32)
        sun=np.maximum(0,np.sin(2*np.pi*(hours/t-.12)))
        re=rng.uniform(9,43,(z,1))*sun+np.maximum(0,rng.normal(6,4,(z,t)))
        re[0]+=rng.uniform(9,23)*sun
        items.append(Profile(f"{name}:{i}",np.maximum(d,15.),re,rng.uniform(5,25,z)))
    return tuple(items)


def candidate_stream(g,x,u,a,rng,groups):
    t=x.T
    controls=np.clip(a,0,1)
    sl=slices(g,t)
    net=(x.demand-x.renewable)
    valuable=tuple(np.argsort(-net.ravel())[:min(8,net.size)])
    allowed=np.r_[rng.permutation(len(u))[:12]]
    continuous=np.r_[rng.permutation(len(a))[:38]]
    items=[]
    for i in allowed:
        v=u.copy(); v[i]^=1
        items.append((v,controls,"bit"))
    for j in continuous:
        y=controls.copy(); y[j]=rng.choice((0.,.2,.5,.8,1.))
        items.append((u,y,"quantity"))
    if groups:
        for i,k in enumerate(valuable):
            z,h=divmod(int(k),t)
            unit=next(j for j,u in enumerate(g.plants) if u.zone==z)
            prev=max(0,h-2)
            v=u.copy()
            v[unit*t+prev:unit*t+h+1]=1
            q=controls.copy()
            q[unit*t+prev:unit*t+h+1]=.9
            items.append((v,q,"ramp_block"))
            # Lower debt after the peak and increase it ahead of payback.
            follow=min(t-2,h+2)
            q=controls.copy()
            q[sl[3].start+z*t+h]=.90
            q[sl[3].start+z*t+follow]=.15
            items.append((u,q,"dr_shift"))
            if g.lines:
                j=min(z,len(g.lines)-1)
                src,dst,_=g.lines[j]
                q=controls.copy()
                q[sl[4].start+j*t+h]=.6 if dst==z else .4
                q[sl[6].start+j*t+h]=.9 if dst==z else .1
                items.append((u,q,"energy_and_reserve"))
    return [items[j] for j in rng.permutation(len(items))]


def step(g,pol,x,z,support,rng,mode,budget=24,shortlist=4):
    h=pol.embedding(z[x.id]); u,a=pol.action(h)
    initial=decode(g,x,u,a)
    c0=operating_cost(g,initial)
    pool,groups=matched_pool(candidate_stream(g,x,u,a,rng,mode in ("mixed","masked")),u,a,budget)
    ranked=[]
    for k,(v,y,kind) in pool:
        trial=decode(g,x,v,y)
        c=operating_cost(g,trial)
        if mode=="masked" and k in groups:
            continue
        if c0-c>=max(1.,.001*c0):
            ranked.append((c,v,y,kind,k in groups))
    ranked.sort(key=lambda t:t[0])
    def value(net,q):
        return operating_cost(g,decode(g,q,*net.action(net.embedding(z[q.id]))))
    before=[value(pol,q) for q in support]
    viable=[]
    for c,v,y,kind,group in ranked[:shortlist]:
        candidate,_=realize(pol,h,u,a,Contract(x.id,v,y,c0-c,c,kind))
        q=decode(g,x,*candidate.action(h))
        if not validate(g,x,q) or abs(operating_cost(g,q)-c)>1e-5:
            raise RuntimeError("Learned update does not reproduce a feasible source target")
        gains=[b-value(candidate,s) for b,s in zip(before,support,strict=True)]
        if sum(d>=1. for d in gains)>len(support)//2 and mean(gains)>0:
            viable.append((mean(gains),c0-c,candidate,group))
    if not viable:
        return pol,False,False,len(pool)
    _,_,p,joint=max(viable,key=lambda row:row[:2])
    return p,True,joint,len(pool)


def metrics(g,pol,test,z):
    vals=[]
    for x in test:
        q=decode(g,x,*pol.action(pol.embedding(z[x.id])))
        if not validate(g,x,q):
            raise RuntimeError("Infeasible test output")
        vals.append(dict(**active_limits(g,q),cost=operating_cost(g,q),backup=float(q.backup.sum()),
                         spill=float(q.spill.sum())))
    return {k:float(mean(x[k] for x in vals)) for k in vals[0]}


def run(out,train_n=20,test_n=16,starts=2,epochs=1,seed=771,matched=False,big_only=False,observe=None,only_modes=None):
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for nz,t in (((3,24),) if big_only else ((2,8),(3,24))):
        for strong in (False,True):
            g=grid_case(nz,strong)
            # Common demand/weather design for both coupling regimes at a fixed size.
            tr,te=np.random.SeedSequence(seed+nz).spawn(2)
            train=scenarios(nz,t,train_n,tr,"train")
            test=scenarios(nz,t,test_n,te,"test")
            X=np.stack([q.features() for q in train])
            mu,std=X.mean(0),X.std(0)
            z={q.id:(q.features()-mu)/np.where(std>1e-9,std,1.) for q in (*train,*test)}
            nb={s.id:sorted([x for x in train if x.id!=s.id],
                            key=lambda x:float(np.sum((z[x.id]-z[s.id])**2)))[:5] for s in train}
            n,m=widths(g,train[0])
            for i in range(starts):
                pol=initialize(900+i,len(mu),n,m)
                bi=pol.binary*.1; bi[:,-1]=.35
                w=pol.continuous*.1; w[:,-1]=.5
                w[slices(g,t)[0],-1]=.50; w[slices(g,t)[1],-1]=.98
                w[slices(g,t)[5],-1]=.65
                init=Policy(pol.representation,bi,w)
                orders=[np.random.default_rng(42+100*i+e).permutation(train_n) for e in range(epochs)]
                results={}
                for mode in (("frozen","isolated","masked","mixed") if matched else ("frozen","isolated","mixed")):
                    if only_modes is not None and mode not in only_modes:
                        continue
                    p=init
                    a=j=k=0
                    if mode!="frozen":
                        for e,order in enumerate(orders):
                            for jdx,idx in enumerate(order):
                                s=train[idx]
                                rng=np.random.default_rng(np.random.SeedSequence([i,e,jdx,416]))
                                p,accepted,joint,count=step(g,p,s,z,nb[s.id],rng,mode)
                                a+=int(accepted); j+=int(joint); k+=count
                    results[mode]=dict(metrics(g,p,test,z),updates=a,joint_updates=j,candidate_evaluations=k)
                    if observe is not None:
                        observe(g,test,z,p,mode,nz,t,strong,i)
                rows.append(dict(zones=nz,hours=t,strong=strong,start=i,arms=results))
            print(nz,t,strong,[(k,round(v["cost"],2)) for k,v in rows[-1]["arms"].items()],flush=True)
            (out/"progress.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    (out/"summary.json").write_text(json.dumps(dict(train_n=train_n,test_n=test_n,starts=starts,
                                                   epochs=epochs,seed=seed,matched=matched,runs=rows),indent=2),encoding="utf-8")


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--train",type=int,default=20)
    a.add_argument("--test",type=int,default=16)
    a.add_argument("--starts",type=int,default=2)
    a.add_argument("--epochs",type=int,default=1)
    a.add_argument("--seed",type=int,default=771)
    a.add_argument("--matched",action="store_true")
    a.add_argument("--big-only",action="store_true")
    args=a.parse_args()
    if args.train<6 or min(args.test,args.starts,args.epochs)<1:
        a.error("At least six training cases and positive sizes required")
    run(args.out,args.train,args.test,args.starts,args.epochs,args.seed,args.matched,args.big_only)


if __name__=="__main__":
    main()

