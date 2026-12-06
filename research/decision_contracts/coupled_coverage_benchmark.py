"""Matched training coverage: replace six grid/day groups with nearby physical and meteorological stress."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

from .coupled_full_distill import Network, case, features, physical
from .coupled_full_outcome import pack
from .coupled_domain_condition import domains, mutate, holdouts, profiles, vec, forward as prior_forward
from .coupled_ood_compiled_both import block
from .coupled_compiled_network import prep
from .coupled_reserve_decoder import score, forward
from .coupled_grid import Plan, Profile, widths
from .coupled_nodal_reserve_bound import measure
from .coupled_compiled_baseline import parameters, proposals, trace


def training_stress(seed,n):
    rng=np.random.default_rng(seed)
    tt=np.arange(8.)
    for j in range(n):
        d=rng.uniform(42,65,(2,1))+rng.normal(0,3,(2,8))
        r=rng.uniform(4,11,(2,1))+np.maximum(0,1-((tt-3.5)/3.3)**2)*rng.uniform(13,34,(2,1))
        z=rng.integers(0,2); h=rng.integers(1,5); dur=rng.integers(2,5)
        d[z,h:h+dur]+=rng.uniform(14,32)
        d[1-z,h:h+dur]-=rng.uniform(0,12)
        r[z,h:h+dur]*=rng.uniform(.1,.45)
        r[1-z]+=rng.normal(0,1.8,8)
        yield Profile(f"training_stress:{j}",d.clip(15),r.clip(0),rng.uniform(3,27,2))


def new_weather(seed,n):
    # Different generator: persistent spatial reversal, synoptic low PV
    # varying independently of onset, and common high-frequency load waviness.
    rng=np.random.default_rng(seed)
    tt=np.arange(8.)
    for j in range(n):
        spread=rng.uniform(13,25)*rng.choice([-1,1])
        phase=np.cos((tt+.35)*np.pi/8+rng.uniform(-.6,.6))
        asym=spread*np.where(tt<rng.uniform(2.4,5.6),.42,1)*phase
        shared=rng.uniform(4,12)*np.sin(2*np.pi*tt/rng.uniform(2.5,4.7)+rng.uniform(0,3))
        d=rng.uniform(52,68,(2,1))+np.stack((asym,-asym))+shared+rng.normal(0,2,(2,8))
        re=rng.uniform(2,10,(2,1))+rng.uniform(7,24,(2,1))*np.maximum(0,np.sin(np.pi*tt/8))
        re*=rng.uniform(.30,.75,(2,1)); re+=rng.normal(0,1,(2,8))
        yield Profile(f"new_weather:{j}",d.clip(15),re.clip(0),rng.uniform(3,27,2))


def replacement_grids(g,seed):
    rng=np.random.default_rng(seed)
    for _ in range(6):
        v=rng.uniform(.91,1.10,(5,4))
        v[:4,1]=rng.uniform(.65,.92,4)
        v[:4,2]=rng.uniform(.74,.97,4)
        v[4,0]=rng.uniform(.62,.92)
        v[4,1]=rng.uniform(1.31,1.75)
        yield mutate(g,v)


def test_grids(g):
    return {
        "near":mutate(g,[[.96,.79,.87,1.06],[1.04,.83,.94,.96],
                         [.98,.84,.83,1.01],[.95,.86,.89,1.05],
                         [.79,1.50,1.,1.]]),
        "far":mutate(g,[[.82,.52,.68,1.10],[.92,.60,.77,1.06],
                        [.80,.53,.70,1.12],[.91,.63,.77,1.06],
                        [.50,1.97,1.,1.]])
    }


def feat(g,xs,ck):
    f=np.column_stack((features(xs),np.tile(vec(g),(len(xs),1))))
    return torch.from_numpy((f-ck["mu"])/ck["sd"])


def train(model,groups,structured,headroom,seed,epochs):
    opt=torch.optim.AdamW(model.parameters(),lr=.00022,weight_decay=.002)
    rng=torch.Generator().manual_seed(seed)
    weights=torch.tensor([1.,500.,500.,1200. if headroom else 0.])/1000.
    for _ in range(epochs):
        for j in torch.randperm(len(groups),generator=rng).tolist():
            g,p,X=groups[j]
            for i in torch.randperm(len(X),generator=rng).split(48):
                q=tuple(x[i] for x in p)
                b,a=model(X[i])
                w=b>=0
                c=score(g,q,w,a,structured)
                row=torch.arange(len(i))
                ix=torch.randint(b.shape[-1],(len(i),),generator=rng)
                alt=w.clone()
                alt[row,ix]=~alt[row,ix]
                with torch.no_grad():
                    d=(score(g,q,alt,a.detach(),structured)-c.detach())@weights
                    tag=torch.where(d<-.03,alt[row,ix],w[row,ix]).float()
                    importance=d.abs().clamp(max=1.)*(d.abs()>.03)
                loss=((c@weights).mean()+.03*(a-a.detach().clamp(0,1)).square().mean()
                     +.8*(nn.functional.binary_cross_entropy_with_logits(
                         b[row,ix],tag,reduction="none")*importance).mean())
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),5.)
                opt.step()


def service_tails(plans):
    rows=[]
    for q in plans:
        bd=q.backup.sum(axis=0)
        rd=q.reserve_shortfall.sum(axis=0)
        rows.append([max(bd),max(rd),max(bd[:-1]+bd[1:]),max(rd[:-1]+rd[1:]),
                     float(max(bd)+max(rd)<1.e-7)])
    r=np.asarray(rows)
    return dict(mean=r.mean(0).tolist(),p95=np.quantile(r,.95,axis=0).tolist())


def launch(seed,ckpath,out,ntrain,ntest,epochs,repeats):
    torch.set_num_threads(1)
    ck=torch.load(ckpath,weights_only=False) # project-owned data
    g=case()
    gg=test_grids(g)
    split={"known_normal":(g,"normal"),"known_front":(g,"front"),
           "known_new":(g,"new"),"near_new":(gg["near"],"new"),
           "far_new":(gg["far"],"new")}
    rng=np.random.SeedSequence(seed).generate_state(40)
    nominal=domains(g,int(rng[0]))
    stressed=list(replacement_grids(g,int(rng[28])))
    groups={}
    for name in ("control","coverage"):
        groups[name]=[]
        for i,base in enumerate(nominal):
            replaced=name=="coverage" and i>=7
            gc=stressed[i-7] if replaced else base
            ta=profiles(int(rng[i+1]),ntrain//2,"normal")
            tb=(tuple(training_stress(int(rng[i+14]),ntrain-ntrain//2)) if replaced else
                profiles(int(rng[i+14]),ntrain-ntrain//2,"front"))
            xs=ta+tb
            groups[name].append((gc,pack(xs),feat(gc,xs,ck)))
    nb,nc=widths(g,profiles(seed,1,"normal")[0])
    models={}
    for name in ("control","coverage"):
        m=Network(len(ck["mu"]),nb,nc)
        m.load_state_dict(ck["models"]["headroom"])
        train(m,groups[name],True,True,int(rng[30]),epochs)
        models[name]=m.eval()
        print("trained",name,flush=True)
    torch.save(dict(mu=ck["mu"],sd=ck["sd"],models={n:m.state_dict() for n,m in models.items()}),out.with_suffix(".pt"))
    tests_out={}
    opts=proposals()
    for tag,(gg,weather) in split.items():
        wseed=int(rng[{"normal":32,"front":33,"new":34}[weather]])
        xs=tuple(new_weather(wseed,ntest)) if weather=="new" else profiles(wseed,ntest,weather)
        cmds={}
        for name,m in models.items():
            (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":m.state_dict()}))
            av=vec(gg).astype(np.float64); node=True
            def fx(x,u=u,c=c,w=w,mu=mu,sd=sd,av=av,node=node):
                return Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,node))
            cmds[name]=fx
            with torch.no_grad():
                b,a=m(feat(gg,xs[:12],ck))
                tru=score(gg,pack(xs[:12]),b>=0,a,node).numpy()[:,:3]
            np.testing.assert_allclose(np.array([physical(gg,fx(x)) for x in xs[:12]]),tru,atol=.09,rtol=0.)
        (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":ck["models"]["headroom"]}))
        av=vec(gg).astype(np.float64)
        cmds["anchor"]=lambda x:Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))
        z=block(gg,xs,cmds,repeats,wseed)
        z["tails"]={k:service_tails([fn(x) for x in xs]) for k,fn in cmds.items()}
        pp=parameters(gg)
        z["decomp"]={"rule":np.mean([measure(gg,x,trace(gg,x,opts,pp)[-1][3][1])
                                  for x in xs],axis=0).tolist()}
        z["decomp"].update({k:np.mean([measure(gg,x,fn(x)) for x in xs],axis=0).tolist()
                           for k,fn in cmds.items()})
        tests_out[tag]=z
        print(tag,json.dumps({k:{"2ms":v.get(2.),"p95":z["times"][k],
                  "tails":z["tails"][k]["p95"]} for k,v in z["comp"].items()}),flush=True)
    out.write_text(json.dumps(dict(seed=seed,ntrain=ntrain,ntest=ntest,epochs=epochs,test=tests_out),
                   indent=2),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ck",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--ntrain",type=int,default=64)
    p.add_argument("--ntest",type=int,default=120)
    p.add_argument("--epochs",type=int,default=14)
    p.add_argument("--repeats",type=int,default=7)
    a=p.parse_args()
    launch(a.seed,a.ck,a.out,a.ntrain,a.ntest,a.epochs,a.repeats)

