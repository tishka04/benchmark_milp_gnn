"""Controlled 2x8 experiment: explicit system features versus the same features masked."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from numba import njit
from torch import nn

from .coupled_full_distill import Network, case, encode, features, fit, physical
from .coupled_full_outcome import pack, score
from .coupled_grid import Plan, widths
from .coupled_pilot import scenarios
from .coupled_compiled_baseline import parameters, proposals, prefix, replay
from .coupled_compiled_network import affine_act, deliver, prep, infer
from .coupled_ood_compiled_both import block, predict_profiles

# Tests differ in combinations, not in topology or dimensions. The hard physical
# extrapolation arm has persistent derating unlike the mostly independent training draws.
def mutate(g, scales):
    v=np.asarray(scales)
    plants=tuple(replace(p,capacity=p.capacity*v[i,0],up=p.up*v[i,1],
        down=p.down*v[i,2],fuel=p.fuel*v[i,3],online=p.online*v[i,3],
        startup=p.startup*v[i,3]) for i,p in enumerate(g.plants))
    return replace(g,plants=plants,lines=((0,1,g.lines[0][2]*v[4,0]),),
                   reserve_fraction=g.reserve_fraction*v[4,1])

def domains(g, seed):
    rng=np.random.default_rng(seed)
    values=rng.uniform(.78,1.22,(12,5,4))
    values[:,4,1]=rng.uniform(.8,1.45,12)
    return [g]+[mutate(g,v) for v in values]

def holdouts(g):
    return {
        "known_grid_normal":(g,"normal"),
        "known_grid_front":(g,"front"),
        "unseen_grid_normal":(mutate(g,[[.93,1.03,.86,1.12],[1.14,.86,1.05,.83],
                                [1.08,.88,1.11,.94],[.88,1.12,.91,1.16],
                                [.84,1.30,1.,1.]]),"normal"),
        "unseen_grid_front":(mutate(g,[[.93,1.03,.86,1.12],[1.14,.86,1.05,.83],
                                [1.08,.88,1.11,.94],[.88,1.12,.91,1.16],
                                [.84,1.30,1.,1.]]),"front"),
        "stress_grid_front":(mutate(g,[[.86,.70,.76,1.15],[.96,.79,.89,1.05],
                                [.85,.71,.76,1.15],[.96,.79,.89,1.05],
                                [.69,1.65,1.,1.]]),"front")
    }

def vec(g):
    u,c=parameters(g)
    return np.r_[u.ravel(),c].astype(np.float32)

def profiles(seed,n,weather):
    return tuple(scenarios(2,8,n,np.random.SeedSequence(seed),"sample")) if weather=="normal" else tuple(predict_profiles(seed,n,"front"))

def teaching(g,x,opts,par):
    _,idx=prefix(x.demand,x.renewable,x.start_soc,*par,opts,0,len(opts),
                 np.full((2,3),np.inf),np.full(2,-1,dtype=np.int64))
    _,q=replay(g,x,opts,par,int(idx[1]))
    return encode(g,x,q)

def refine(model,groups,matrix,epochs,seed):
    rng=torch.Generator().manual_seed(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.00022,weight_decay=.002)
    indices=torch.arange(model.nbits)
    weights=torch.tensor([1.,500.,500.])/1000.
    for _ in range(epochs):
        for j in torch.randperm(len(groups),generator=rng).tolist():
            g,p,_=groups[j]
            X=matrix[j]
            for ii in torch.randperm(len(X),generator=rng).split(48):
                q=tuple(x[ii] for x in p)
                b,a=model(X[ii])
                w=b>=0
                c=score(g,q,w,a)
                row=torch.arange(len(ii))
                i=indices[torch.randint(len(indices),(len(ii),),generator=rng)]
                alt=w.clone()
                alt[row,i]=~alt[row,i]
                with torch.no_grad():
                    d=(score(g,q,alt,a.detach())-c.detach())@weights
                    tag=torch.where(d<-.03,alt[row,i],w[row,i]).float()
                    strength=d.abs().clamp(max=1.)*(d.abs()>.03)
                loss=((c@weights).mean()+.03*(a-a.detach().clamp(0,1)).square().mean()
                     +.8*(nn.functional.binary_cross_entropy_with_logits(
                         b[row,i],tag,reduction="none")*strength).mean())
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),5.)
                opt.step()

@njit(cache=True)
def forward(d,r,s,u,c,ws,mu,sd,asset):
    f=np.concatenate((d.ravel(),r.ravel(),(d-r).ravel(),s,asset))
    f=(f-mu)/sd
    h=affine_act(ws[0],ws[1],f)
    h=affine_act(ws[2],ws[3],h)
    return deliver(d,r,s,u,c,ws[4]@h+ws[5],ws[6]@h+ws[7]+.5)

def run(seed,out,ntrain,ntest,epochs,repeats,older):
    torch.set_num_threads(1)
    g=case()
    tests=holdouts(g)
    rng=np.random.SeedSequence(seed).generate_state(40)
    opts=proposals()
    groups=[]; mats=[]; targets=[]
    for j,gx in enumerate(domains(g,int(rng[0]))):
        xs=profiles(int(rng[j+1]),ntrain//2,"normal")+profiles(int(rng[j+14]),ntrain-ntrain//2,"front")
        pp=parameters(gx)
        groups.append((gx,pack(xs),xs))
        targets.append(tuple(np.asarray(a,np.float32) for a in zip(*(teaching(gx,x,opts,pp) for x in xs))))
        mats.append(np.column_stack((features(xs),np.tile(vec(gx),(len(xs),1)))))
    f=np.concatenate(mats)
    mu=f.mean(0)
    fm=f.std(0)
    # Fully constant attributes keep zero normalized values and cannot leak grid identity.
    sd=np.where(fm<1.e-4,1.,fm)
    tars=tuple(np.concatenate(k) for k in zip(*targets))
    k=len(vec(g))
    nb,nc=widths(g,groups[0][2][0])
    models={}
    for conditioned in (False,True):
        name="conditioned" if conditioned else "masked"
        mat=[]
        for m in mats:
            z=(m-mu)/sd
            if not conditioned:
                z[:,-k:]=0.
            mat.append(torch.from_numpy(z))
        torch.manual_seed(seed)
        model=Network(f.shape[1],nb,nc)
        fit(model,torch.cat(mat),tars,55,seed,.001)
        refine(model,groups,mat,epochs,seed+7)
        models[name]=model.eval().state_dict()
        print("trained",name,flush=True)
    ck=dict(mu=mu,sd=sd,models=models)
    torch.save(ck,out.with_suffix(".pt"))
    ck_old=torch.load(older,weights_only=False) if older is not None else None
    data={}
    for i,(tag,(gx,weather)) in enumerate(tests.items()):
        # Reuse the same weather-domain days between known/unseen grids (not between seeds).
        xs=profiles(int(rng[31+(weather=="front")]),ntest,weather)
        pp=parameters(gx)
        funcs={}
        for name,state in models.items():
            (u,c),w,_,_=prep(gx,dict(mu=mu,sd=sd,models={"outcome":state}))
            asset=(vec(gx) if name=="conditioned" else mu[-k:]).astype(np.float64)
            def fx(x,w=w,u=u,c=c,asset=asset):
                return Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu.astype(np.float64),
                                     sd.astype(np.float64),asset))
            funcs[name]=fx
            model=Network(len(mu),nb,nc)
            model.load_state_dict(state)
            for x in xs[:4]:
                v=torch.from_numpy(((np.r_[features([x])[0],asset]-mu)/sd).astype(np.float32))
                np.testing.assert_allclose(physical(gx,fx(x)),physical(gx,model.plan(gx,x,v)),atol=.07,rtol=0.)
        if ck_old is not None:
            loaded=prep(gx,ck_old)
            funcs["prior"]=lambda x:infer(x,loaded)
        data[tag]=block(gx,xs,funcs,repeats,int(rng[31+i]))
        q=data[tag]
        print(tag,json.dumps({"baseline":q["compiled_means"][-1][1],
                      **{k:{"2ms":v[2.]["service"],"coverage":v[2.]["completion"],
                        "ms":q["times"][k]} for k,v in q["comp"].items()}}),flush=True)
    out.write_text(json.dumps(dict(seed=seed,ntrain=ntrain,ntest=ntest,epochs=epochs,test=data),indent=2),
                   encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--old",type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--ntrain",type=int,default=48)
    p.add_argument("--ntest",type=int,default=80)
    p.add_argument("--epochs",type=int,default=14)
    p.add_argument("--repeats",type=int,default=7)
    a=p.parse_args()
    run(a.seed,a.out,a.ntrain,a.ntest,a.epochs,a.repeats,a.old)

