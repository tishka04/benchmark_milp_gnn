"""Physics-only redispatch learning with a guarded emergency objective."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from .coupled_extreme_tail import events,Network,case,profiles,pack,replacement_grids,test_grids,feat,score
from .coupled_coverage_benchmark import new_weather,prep,vec,Plan,Profile,forward,widths
from .coupled_ood_compiled_both import block
from .coupled_domain_condition import mutate
from .coupled_extreme_counts import count

def hard_grid(g):
    return mutate(g,[[.86,.64,.60,1.08],[.89,.57,.81,1.01],
                     [.93,.56,.67,1.07],[.83,.64,.70,1.08],
                     [.56,1.81,1.,1.]])

def twin(seed,n):
    rng=np.random.default_rng(seed+734)
    h=np.arange(8.)
    for i,x in enumerate(new_weather(seed,n)):
        d,re=x.demand.copy(),x.renewable.copy()
        z=rng.integers(2)
        d[z]+=rng.uniform(14,32)*np.exp(-.5*((h-rng.uniform(.8,2.4))/.9)**2)
        d[1-z]+=rng.uniform(17,34)*np.exp(-.5*((h-rng.uniform(5.2,6.8))/1.1)**2)
        re*=rng.uniform(.24,.57,(2,1))
        yield Profile(f"twin:{i}",d,re,x.start_soc)

def fit(m,groups,seed,epochs,guard):
    rng=torch.Generator().manual_seed(seed)
    m.core.requires_grad_(False)
    m.b.requires_grad_(False)
    opt=torch.optim.AdamW(m.c.parameters(),lr=.00022,weight_decay=.002)
    for _ in range(epochs):
        for j in torch.randperm(len(groups),generator=rng).tolist():
            g,p,X,anchor,stress=groups[j]
            for i in torch.randperm(len(X),generator=rng).split(48):
                b,a=m(X[i])
                c,backup,lack=score(g,tuple(x[i] for x in p),b>=0,a,True,details=True)
                # Same service objective, plus direct penalty for extra
                # emergency at a specific zone-and-hour (active only under stress).
                obj=(c[:,0]/1000.+1.2*c[:,1]+1.6*c[:,2]+1.5*c[:,3])
                if guard and stress:
                    excess=(backup-anchor[i]).clamp(min=0)
                    obj=obj+4.*excess.sum((1,2))+2.*excess.amax((1,2))
                loss=obj.mean()+.03*(a-a.detach().clamp(0,1)).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.c.parameters(),5.)
                opt.step()

def launch(ckpath,v5path,out,seed,n,epochs):
    torch.set_num_threads(1)
    ck=torch.load(ckpath,weights_only=False)
    v5=torch.load(v5path,weights_only=False)
    g=case(); far=test_grids(g)["far"]
    nb,nc=widths(g,profiles(seed,1,"normal")[0])
    base=Network(len(ck["mu"]),nb,nc)
    base.load_state_dict(ck["models"]["service_first"])
    groups=[]
    for j in range(6):
        gg=g if j<2 else list(replacement_grids(far,seed+7))[j-2]
        xs=profiles(seed+j,64,"normal") if j<2 else tuple(events(seed+j,64,("front" if j<4 else "compound")))
        X=feat(gg,xs,ck); q=pack(xs)
        with torch.no_grad():
            b,a=base(X)
            _,back,_=score(gg,q,b>=0,a,True,details=True)
        groups.append((gg,q,X,back,j>=2))
    states={"anchor":ck["models"]["service_first"],"v5":v5["models"]["coverage"]}
    for name in ("redispatch","guard"):
        m=Network(len(ck["mu"]),nb,nc)
        m.load_state_dict(states["anchor"])
        fit(m,groups,seed+20,epochs,name=="guard")
        states[name]=m.state_dict()
        for k in states["anchor"]:
            if not k.startswith("c."):
                assert torch.equal(states[name][k],states["anchor"][k])
        print("trained",name,flush=True)
    torch.save(dict(mu=ck["mu"],sd=ck["sd"],models=states),out.with_suffix(".pt"))
    results={}
    for tag,gg,xs in [
        ("normal",g,profiles(seed+100,n,"normal")),
        ("severe_weather",far,tuple(new_weather(seed+101,n))),
        ("compound_holdout",hard_grid(g),tuple(twin(seed+102,n)))]:
        cmds={}
        for name,state in states.items():
            (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":state}))
            av=vec(gg).astype(float)
            cmds[name]=lambda x,u=u,c=c,w=w,mu=mu,sd=sd,av=av:Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))
        data=block(gg,xs,cmds,5,seed+103)
        for x in xs:
            q=cmds["anchor"](x)
            for name in ("redispatch","guard"):
                assert np.array_equal(q.on,cmds[name](x).on)
        data["counts"]={k:count(data,k) for k in cmds}
        data["pointwise_worse"]={k:int(sum(np.any(cmds[k](x).backup>cmds["anchor"](x).backup+1e-6) for x in xs))
                                 for k in ("redispatch","guard")}
        results[tag]=data
        print(tag,{name:data["comp"][name][2.]["service"]["delta"] for name in cmds},data["counts"],flush=True)
        out.write_text(json.dumps(dict(seed=seed,n=n,epochs=epochs,test=results),indent=2),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ck",type=Path,required=True)
    p.add_argument("--v5",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--epochs",type=int,default=24)
    a=p.parse_args()
    launch(a.ck,a.v5,a.out,a.seed,a.n,a.epochs)


