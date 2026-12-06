"""Matched tail-risk fine-tuning, with no solver in training or inference."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from numba import njit
from .coupled_compiled_baseline import parameters
from .coupled_reserve_decoder import deliver
from .coupled_compiled_network import affine_act
from .coupled_coverage_benchmark import (
    Network,case,profiles,pack,replacement_grids,test_grids,feat,score,
    prep,vec,Plan,Profile,forward,new_weather,service_tails,widths)
from .coupled_ood_compiled_both import block

def events(seed,n,kind):
    rng=np.random.default_rng(seed)
    for i,x in enumerate(new_weather(seed,n)):
        d,re=x.demand.copy(),x.renewable.copy()
        z=rng.integers(2)
        h=rng.integers(1,5)
        if kind=="front":
            w=np.arange(8)-h
            d[z]+=rng.uniform(10,30)*np.exp(-abs(w)/1.8)
            re[z]*=rng.uniform(.15,.55)
        else:
            # Held out family: sustained drop in renewable output
            # plus abrupt load increase in the opposite zone afterwards.
            d[z,h:h+3]+=rng.uniform(10,25)
            re[:,h:h+4]*=rng.uniform(.2,.65)
            d[1-z,h+2:]+=rng.uniform(8,18)
        yield Profile(f"{kind}:{i}",d,re,x.start_soc)

@njit(cache=True)
def margin(d,r,u,c,enabled):
    t=d.shape[1]
    result=np.zeros((4,t))
    if enabled:
        for z in range(2):
            a=2*z
            b=2*(1-z)
            for h in range(t):
                worst=-1e9
                accum=0.
                for k in range(h,min(t,h+4)):
                    local=min(u[a,0],(k+1)*u[a,1])+min(u[a+1,0],(k+1)*u[a+1,1])
                    other=min(u[b,0],(k+1)*u[b,1])+min(u[b+1,0],(k+1)*u[b+1,1])
                    transfer=min(c[0],max(0.,other+r[1-z,k]-d[1-z,k]*(1.+c[11])))
                    gap=d[z,k]*(1.+c[11])-r[z,k]-local-transfer
                    worst=max(worst,gap)
                    accum+=max(0.,gap)
                result[z,h]=worst/40.
                result[2+z,h]=accum/(4.*40.)
    return result.ravel()

@njit(cache=True)
def forward_margin(d,r,s,u,c,ws,mu,sd,asset,enabled):
    f=np.concatenate(((np.concatenate((d.ravel(),r.ravel(),(d-r).ravel(),s,asset))-mu)/sd,
                      margin(d,r,u,c,enabled)))
    h=affine_act(ws[0],ws[1],f)
    h=affine_act(ws[2],ws[3],h)
    return deliver(d,r,s,u,c,ws[4]@h+ws[5],ws[6]@h+ws[7]+.5,True)

def augment(g,xs,X,enabled):
    u,c=parameters(g)
    a=np.asarray([margin(x.demand,x.renewable,u,c,enabled) for x in xs],np.float32)
    return torch.column_stack((X,torch.from_numpy(a)))

def fine_tune(model,groups,seed,epochs,risk,priority=False):
    opt=torch.optim.AdamW(model.parameters(),lr=.00022,weight_decay=.002)
    rng=torch.Generator().manual_seed(seed)
    weights=torch.tensor([1.,500.,500.,1200.])/1000.
    severity_weights=torch.tensor([0.,1.,3. if priority else 1.,.5])
    def base_weights(stress):
        return weights+torch.tensor([0.,0.,1.5 if priority and stress else 0.,0.])
    def criterion(c,stress):
        energy=c@base_weights(stress)
        if stress and risk:
            severity=c@severity_weights
            # Worst-quartile gradient for stress batches only.
            w=torch.zeros_like(severity)
            w.scatter_(0,severity.detach().topk(max(1,len(severity)//4)).indices,1.)
            energy=energy+1.5*w*severity
        return energy
    for _ in range(epochs):
        for j in torch.randperm(len(groups),generator=rng).tolist():
            g,p,X,stress=groups[j]
            for i in torch.randperm(len(X),generator=rng).split(48):
                q=tuple(x[i] for x in p)
                b,a=model(X[i])
                w=b>=0
                c=score(g,q,w,a,True)
                base=criterion(c,stress)
                row=torch.arange(len(i))
                ix=torch.randint(b.shape[-1],(len(i),),generator=rng)
                alt=w.clone()
                alt[row,ix]=~alt[row,ix]
                with torch.no_grad():
                    ac=score(g,q,alt,a.detach(),True)
                    delta=ac-c.detach()
                    d=delta@base_weights(stress)
                    # Compare using the original batch's tail membership,
                    # so an action's sign isn't changed by other rows.
                    if stress and risk:
                        idx=(c@severity_weights).topk(max(1,len(c)//4)).indices
                        d[idx]+=1.5*(delta@severity_weights)[idx]
                    tag=torch.where(d<-.03,alt[row,ix],w[row,ix]).float()
                    importance=d.abs().clamp(max=1.)*(d.abs()>.03)
                loss=(base.mean()+.03*(a-a.detach().clamp(0,1)).square().mean()
                     +.8*(nn.functional.binary_cross_entropy_with_logits(
                         b[row,ix],tag,reduction="none")*importance).mean())
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),5.)
                opt.step()

def launch(ckpath,out,seed,n,epochs,priority,lookahead):
    torch.set_num_threads(1)
    ck=torch.load(ckpath,weights_only=False)
    g=case()
    far=test_grids(g)["far"]
    groups=[]
    augmented=[]
    for j in range(4):
        gg=g if j<2 else list(replacement_grids(far,seed+7))[j-2]
        xs=profiles(seed+j,64,"normal") if j<2 else tuple(events(seed+j,64,"front"))
        groups.append((gg,pack(xs),feat(gg,xs,ck),j>=2))
        augmented.append(xs)
    nb,nc=widths(g,profiles(seed,1,"normal")[0])
    states={"v5":ck["models"]["coverage"]}
    arms=[("mean",False),("tail",True)]
    if priority:
        arms.append(("service_first",True))
    if lookahead:
        arms=[("masked",True),("lookahead",True)]
    for name,risk in arms:
        m=Network(len(ck["mu"])+(32 if lookahead else 0),nb,nc)
        init=states["v5"].copy()
        if lookahead:
            init["core.0.weight"]=nn.functional.pad(init["core.0.weight"],(0,32))
            train_groups=[(gg,p,augment(gg,xs,X,name=="lookahead"),stress)
                          for (gg,p,X,stress),xs in zip(groups,augmented,strict=True)]
        else:
            train_groups=groups
        fine_tune_args=(m,train_groups,seed+6,epochs,risk)
        m.load_state_dict(init)
        fine_tune(*fine_tune_args,priority=lookahead or name=='service_first')
        states[name]=m.state_dict()
        print("trained",name,flush=True)
    torch.save(dict(mu=ck["mu"],sd=ck["sd"],models=states),out.with_suffix(".pt"))
    results={}
    for tag,gg,xs in [
        ("normal",g,profiles(seed+100,n,"normal")),
        ("severe_weather",far,tuple(new_weather(seed+101,n))),
        ("compound_holdout",far,tuple(events(seed+102,n,"compound")))]:
        cmds={}
        for name,state in states.items():
            (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":state}))
            av=vec(gg).astype(float)
            if lookahead and name!="v5":
                cmds[name]=lambda x,u=u,c=c,w=w,mu=mu,sd=sd,av=av,e=name=="lookahead":Plan(*forward_margin(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,e))
            else:
                cmds[name]=lambda x,u=u,c=c,w=w,mu=mu,sd=sd,av=av:Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))
        b=block(gg,xs,cmds,5,seed+103)
        b["tails"]={k:service_tails([fn(x) for x in xs]) for k,fn in cmds.items()}
        for name,_ in arms:
            diffs=np.array([np.array(row["values"][name])-row["values"]["v5"] for row in b["days"]])
            boots=diffs[np.random.default_rng(seed).integers(0,n,(5000,n))].mean(1)
            b[name+"_vs_v5"]=[diffs.mean(0).tolist(),np.quantile(boots,[.025,.975],axis=0).T.tolist()]
        results[tag]=b
        print(tag,b[("lookahead" if lookahead else "tail")+"_vs_v5"],flush=True)
        out.write_text(json.dumps(dict(seed=seed,n=n,epochs=epochs,test=results),indent=2),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ck",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--epochs",type=int,default=22)
    p.add_argument("--priority",action="store_true")
    p.add_argument("--lookahead",action="store_true")
    a=p.parse_args()
    launch(a.ck,a.out,a.seed,a.n,a.epochs,a.priority,a.lookahead)

