"""Double-anchor learning from physics-only corrections, without MILP labels."""
import argparse
from pathlib import Path
import numpy as np
import torch

from .coupled_v6_compound_local import (
    Head, case, encode, evaluate, events, local_weather, lull, mutate, pack, profiles, roll_grids, score,
)


def refine(g,q,bits,floor,other,caps,steps=32):
    """Fixed compute; select only corrections under all three anchor caps."""
    lo,hi=floor-.35,floor+.35
    target=floor.clone()
    best=caps[:,2].clone()+1.e-5
    ok=torch.zeros(len(floor),dtype=torch.bool)
    for frac,weight in ((0.,3.),(1.,6.)):
        x=(floor+frac*(other-floor)).maximum(lo).minimum(hi).detach().requires_grad_()
        opt=torch.optim.Adam([x],lr=.022)
        for k in range(steps+1):
            v=score(g,q,bits,x,True)
            cp=(v[:,0]-caps[:,0])/1000.
            rv=v[:,1]-caps[:,1]
            em=v[:,2]-caps[:,2]
            with torch.no_grad():
                good=(cp<=2.e-6)&(rv<=2.e-5)&(em<=2.e-5)&((v[:,2]<best-1.e-6)|~ok)
                target[good]=x[good]
                best[good]=v[good,2]
                ok |= good
            if k==steps:
                break
            loss=(1.1*em + .35*cp + 3.*cp.relu() + weight*rv.relu()
                  + .22*rv + .25*(x-floor).square().mean(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                x.copy_(x.maximum(lo).minimum(hi))
    return target,ok


def train(root,out,seed,ckid,ntrain,epochs):
    ck=torch.load(root/f"v6_floor_guard_{ckid}.pt",weights_only=False)
    g=case(); groups=[]; stats={}
    gen=np.random.default_rng(seed+127)
    for j in range(12):
        sf=gen.uniform(.85,1.14,(5,4))
        sf[:4,0]=gen.uniform(.77,.98,4)
        sf[:4,1]=gen.uniform(.47,.81,4)
        sf[:4,2]=gen.uniform(.58,.93,4)
        sf[4]=[gen.uniform(.41,.78),gen.uniform(1.40,2.2),1.,1.]
        gg=g if j<2 else mutate(g,sf)
        if j<3:
            xs=profiles(seed+j,ntrain,"normal")
        elif j%2:
            xs=tuple(local_weather(seed+j,ntrain,j>=6))
        else:
            xs=tuple(events(seed+j,ntrain,"compound" if j>=6 else "front"))
        F,bit,a=encode(gg,xs,ck)
        q=pack(xs)
        va=score(gg,q,bit,a,True)
        caps={}; targets={}; valid={}
        if j>=6:
            replay={**ck,"models":{"floor":ck["models"]["replay"]}}
            _,br,b=encode(gg,xs,replay)
            assert torch.equal(br,bit)
            vb=score(gg,q,bit,b,True)
        else:
            b=a
            vb=va
        for name in ("single","dual"):
            cap=torch.minimum(va,vb) if name=="dual" else va
            if j>=6:
                target,ok=refine(gg,q,bit,a,b,cap)
                eval_t=score(gg,q,bit,target,True)
                gain=cap[:,2]-eval_t[:,2]
                stats[f"{j}:{name}"]=[int(ok.sum()),int((ok&(gain>.02)).sum()),
                                      float(gain[ok].mean()) if ok.any() else None]
                print("teacher",j,name,stats[f"{j}:{name}"],flush=True)
            else:
                target=a
                ok=torch.ones(len(a),dtype=torch.bool)
            targets[name]=score(gg,q,bit,target,True,trace=True)[-1]
            caps[name]=cap;valid[name]=ok
        groups.append((gg,q,F,bit,a,caps,targets,valid,j>=6))
    states={}
    for name in ("single","dual"):
        torch.manual_seed(seed+7)
        m=Head(True)
        fit(m,groups,name,seed+20,epochs)
        states[name]=m.state_dict()
        print("trained",name,flush=True)
    artifact={**ck,"heads":states,"head_sharing":{"single":True,"dual":True},
              "head_control":"single","opportunities":stats}
    torch.save(artifact,out.with_suffix(".pt"))
    return artifact


def fit(model,groups,name,seed,epochs):
    opt=torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.002)
    rng=torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for j in torch.randperm(len(groups),generator=rng).tolist():
            g,q,F,bit,a,caps,targets,valid,stress=groups[j]
            for i in torch.randperm(len(a),generator=rng).split(64):
                delta=model(F[i])
                val,_,_,trace=score(g,tuple(p[i] for p in q),bit[i],a[i]+delta,True,trace=True)
                v=caps[name][i]
                price=(val[:,0]-v[:,0])/1000.
                reserve=val[:,1]-v[:,1]
                backup=val[:,2]-v[:,2]
                traj=0.
                for k,scale in (("thermal",20.),("battery",10.),("debt",10.),("flow",15.),("reserve",9.)):
                    traj=traj+((trace[k]-targets[name][k][i])/scale).square().flatten(1).mean(1)
                if stress:
                    loss=1.6*backup+.65*price+2.*price.relu()+5.*reserve.relu()+.1*reserve
                    loss=loss+10.*traj*valid[name][i]+2.*delta.square().mean(1)
                else:
                    loss=2.*(price.relu()+reserve.relu()+backup.relu())+14.*traj+50.*delta.square().mean(1)
                opt.zero_grad()
                loss.mean().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
                opt.step()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--ckid",type=int,required=True)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--ntrain",type=int,default=96)
    p.add_argument("--n",type=int,default=96)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--eval-only",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    ck=torch.load(a.out.with_suffix(".pt"),weights_only=False) if a.eval_only else train(a.root,a.out,a.seed,a.ckid,a.ntrain,a.epochs)
    evaluate(ck,a.out,a.seed,a.n,a.reverse)

