"""Matched fine-tuning ablation of nodal residual thermal parameterization."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

from .coupled_full_distill import Network, case, features, physical
from .coupled_full_outcome import pack
from .coupled_domain_condition import domains, holdouts, profiles, vec, forward as prior_forward
from .coupled_ood_compiled_both import block
from .coupled_compiled_network import prep
from .coupled_nodal_decoder import score, forward
from .coupled_grid import Plan, Profile, widths


def shear(seed,n):
    rng=np.random.default_rng(seed)
    t=np.arange(8.)
    for j in range(n):
        change=rng.uniform(2,5)
        trend=np.tanh((t-change)/rng.uniform(.4,1.3))
        trend*=rng.choice([-1,1])*rng.uniform(14,22)
        tick=rng.integers(1,6)
        zone=rng.integers(0,2)
        d=rng.uniform(47,63,(2,1))+np.stack((trend,-trend))+rng.normal(0,2,(2,8))
        d[zone,tick:tick+2]+=rng.uniform(17,30)
        re=rng.uniform(3,10,(2,1))+rng.uniform(15,35,(2,1))*np.maximum(0,1-((t-3.5)/3.3)**2)
        re+=rng.normal(0,1.5,(2,8))
        slot=rng.integers(2,5)
        re[1-zone,slot:slot+2]*=rng.uniform(.03,.25)
        yield Profile(f"shear:{j}",d.clip(15),re.clip(0),rng.uniform(3,27,2))


def feat(g,xs,ck):
    f=np.column_stack((features(xs),np.tile(vec(g),(len(xs),1))))
    return torch.from_numpy((f-ck["mu"])/ck["sd"])


def train(model,groups,centered,seed,epochs):
    opt=torch.optim.AdamW(model.parameters(),lr=.00022,weight_decay=.002)
    rng=torch.Generator().manual_seed(seed)
    weights=torch.tensor([1.,500.,500.])/1000.
    for _ in range(epochs):
        for j in torch.randperm(len(groups),generator=rng).tolist():
            g,p,X=groups[j]
            for i in torch.randperm(len(X),generator=rng).split(48):
                q=tuple(x[i] for x in p)
                b,a=model(X[i])
                w=b>=0
                c=score(g,q,w,a,centered)
                row=torch.arange(len(i))
                ix=torch.randint(b.shape[-1],(len(i),),generator=rng)
                alt=w.clone()
                alt[row,ix]=~alt[row,ix]
                with torch.no_grad():
                    d=(score(g,q,alt,a.detach(),centered)-c.detach())@weights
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
    tests=holdouts(g)
    stress=tests["stress_grid_front"][0]
    split={"known_normal":(g,"normal"),"known_front":(g,"front"),
           "known_shear":(g,"shear"),"stress_shear":(stress,"shear"),
           "stress_front":(stress,"front")}
    rng=np.random.SeedSequence(seed).generate_state(40)
    gs=domains(g,int(rng[0]))
    groups=[]
    for i,gg in enumerate(gs):
        xs=profiles(int(rng[i+1]),ntrain//2,"normal")+profiles(int(rng[i+14]),ntrain-ntrain//2,"front")
        groups.append((gg,pack(xs),feat(gg,xs,ck)))
    nb,nc=widths(g,profiles(seed,1,"normal")[0])
    models={}
    for name in ("independent","nodal"):
        m=Network(len(ck["mu"]),nb,nc)
        m.load_state_dict(ck["models"]["conditioned"])
        train(m,groups,name=="nodal",int(rng[30]),epochs)
        models[name]=m.eval()
        print("trained",name,flush=True)
    torch.save(dict(mu=ck["mu"],sd=ck["sd"],models={n:m.state_dict() for n,m in models.items()}),out.with_suffix(".pt"))
    tests_out={}
    for tag,(gg,weather) in split.items():
        wseed=int(rng[{"normal":32,"front":33,"shear":34}[weather]])
        xs=tuple(shear(wseed,ntest)) if weather=="shear" else profiles(wseed,ntest,weather)
        cmds={}
        for name,m in models.items():
            (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":m.state_dict()}))
            av=vec(gg).astype(np.float64); node=name=="nodal"
            def fx(x,u=u,c=c,w=w,mu=mu,sd=sd,av=av,node=node):
                return Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,node))
            cmds[name]=fx
            with torch.no_grad():
                b,a=m(feat(gg,xs[:12],ck))
                tru=score(gg,pack(xs[:12]),b>=0,a,node).numpy()
            np.testing.assert_allclose(np.array([physical(gg,fx(x)) for x in xs[:12]]),tru,atol=.07,rtol=0.)
        (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":ck["models"]["conditioned"]}))
        av=vec(gg).astype(np.float64)
        cmds["anchor"]=lambda x:Plan(*prior_forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av))
        z=block(gg,xs,cmds,repeats,wseed)
        z["tails"]={k:service_tails([fn(x) for x in xs]) for k,fn in cmds.items()}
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
    p.add_argument("--ntest",type=int,default=80)
    p.add_argument("--epochs",type=int,default=16)
    p.add_argument("--repeats",type=int,default=7)
    a=p.parse_args()
    launch(a.seed,a.ck,a.out,a.ntrain,a.ntest,a.epochs,a.repeats)

