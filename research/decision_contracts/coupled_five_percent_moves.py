"""Learn from coordinated thermal/renewable moves, evaluated without a solver at inference."""
import argparse,json
from pathlib import Path
import numpy as np
import torch

from .coupled_extreme_tail import Network,case,profiles,pack,replacement_grids,test_grids,feat,score,events
from .coupled_extreme_guarded import hard_grid,twin
from .coupled_coverage_benchmark import new_weather,prep,vec,Plan,forward,widths
from .coupled_ood_compiled_both import block
from .coupled_reference import solve_reference
from .coupled_extreme_counts import count

def sample_target(g,profile,w,a,base,rng):
    # Each candidate changes renewable priority and thermal setpoint jointly
    # for an entire zone, plus a small movement in economic plant split.
    d,re,s0=profile
    t=d.shape[-1]
    sel=a.detach().clamp(0,1)
    best=base[:,0].detach()
    spare=base[:,1:3].detach()
    selected=torch.zeros((len(a),),dtype=torch.bool)
    for k in range(6):
        q=a.detach().clamp(0,1).clone()
        z=k%2
        allhours=k<4
        start=int(torch.randint(max(1,t-2),(1,),generator=rng))
        h=slice(None) if allhours else slice(start,start+3)
        bump=(.18 if k<2 else .3)
        q[:,4*t+z*t:4*t+(z+1)*t][:,h]+=bump
        q[:,(2*z)*t:(2*z+1)*t][:,h]-=(.10 if k<2 else .05)
        p0,p1=g.plants[2*z:2*z+2]
        q[:,(2*z+1)*t:(2*z+2)*t][:,h]+=(.14 if p0.fuel<p1.fuel else -.14)
        q=q.clamp(0,1)
        val=score(g,profile,w,q,True)
        good=(val[:,0]<best-1.) & (val[:,1:3]<=spare+1.e-4).all(1)
        sel=torch.where(good[:,None],q,sel)
        best=torch.where(good,val[:,0],best)
        selected|=good
    return sel,selected

def fit(m,groups,seed,epochs,moves):
    rng=torch.Generator().manual_seed(seed)
    m.core.requires_grad_(False)
    m.b.requires_grad_(False)
    opt=torch.optim.AdamW(m.c.parameters(),lr=.00026,weight_decay=.002)
    picked=total=0
    for _ in range(epochs):
        for j in torch.randperm(len(groups),generator=rng).tolist():
            g,p,X=groups[j]
            for i in torch.randperm(len(X),generator=rng).split(64):
                b,a=m(X[i]); w=b>=0; q=tuple(x[i] for x in p)
                val=score(g,q,w,a,True)
                with torch.no_grad():
                    target,valid=sample_target(g,q,w,a,val,rng)
                picked+=int(valid.sum()); total+=len(valid)
                diff=(a[:,:6*q[0].shape[-1]]-target[:,:6*q[0].shape[-1]]).square().mean(1)
                # Same scored candidates and gradient budget for both arms.
                goal=(val[:,0]/1000.+.65*val[:,1]+1.25*val[:,2]+.45*val[:,3])
                loss=goal.mean()+.07*(a-a.detach().clamp(0,1)).square().mean()
                if moves:
                    loss=loss+35.*(diff*valid).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.c.parameters(),5.)
                opt.step()
    return picked/total

def run(root,out,seed,n,epochs,anchor):
    torch.set_num_threads(1)
    ck=torch.load(root/f"extreme_guard_{anchor}.pt",weights_only=False)
    g=case(); far=test_grids(g)["far"]
    nb,nc=widths(g,profiles(seed,1,"normal")[0])
    groups=[]
    for j in range(6):
        gg=g if j<3 else list(replacement_grids(far,seed+7))[j-3]
        xs=profiles(seed+j,128,"normal") if j<3 else tuple(events(seed+j,128,("front" if j<5 else "compound")))
        groups.append((gg,pack(xs),feat(gg,xs,ck)))
    states={"anchor":ck["models"]["anchor"]}
    for name in ("gradient","moves"):
        m=Network(len(ck["mu"]),nb,nc)
        m.load_state_dict(states["anchor"])
        share=fit(m,groups,seed+20,epochs,name=="moves")
        states[name]=m.state_dict()
        print("trained",name,round(share,4),flush=True)
    torch.save(dict(mu=ck["mu"],sd=ck["sd"],models=states),out.with_suffix(".pt"))
    results={}
    for tag,gg,xs in [("normal",g,profiles(seed+100,n,"normal")),
                      ("severe",far,tuple(new_weather(seed+101,n))),
                      ("compound",hard_grid(g),tuple(twin(seed+102,n)))]:
        cmds={}
        for name,state in states.items():
            (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":state}))
            av=vec(gg).astype(float)
            cmds[name]=lambda x,u=u,c=c,w=w,mu=mu,sd=sd,av=av:Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))
        b=block(gg,xs,cmds,4,seed+103)
        b["counts"]={k:count(b,k) for k in cmds}
        refs=[solve_reference(gg,x,time_limit=3.,mip_rel_gap=1e-8) for x in xs]
        assert all(r.plan is not None and r.lower>0 for r in refs)
        b["reference"]=[dict(lo=r.lower,hi=r.upper,res=float(r.plan.reserve_shortfall.sum()),
                             back=float(r.plan.backup.sum())) for r in refs]
        b["median_gap"]={}
        for name in cmds:
            p=np.asarray([r["values"][name] for r in b["days"]])
            z=np.asarray([[r.upper,r.lower] for r in refs])
            gq=100.*(p[:,0,None]/z-1.)
            rng=np.random.default_rng(seed+103)
            boots=np.median(gq[rng.integers(0,n,(5000,n))],axis=1)
            b["median_gap"][name]=dict(interval=np.median(gq,axis=0).tolist(),
                ci=np.quantile(boots,[.025,.975],axis=0).T.tolist())
        results[tag]=b
        print(tag,b["median_gap"],flush=True)
        out.write_text(json.dumps(dict(seed=seed,n=n,epochs=epochs,test=results),indent=2),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--anchor",type=int,required=True)
    p.add_argument("--n",type=int,default=48)
    p.add_argument("--epochs",type=int,default=36)
    a=p.parse_args()
    run(a.root,a.out,a.seed,a.n,a.epochs,a.anchor)

