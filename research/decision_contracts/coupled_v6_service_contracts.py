"""Training-only search for coordinated service-improving corrections."""
import argparse,json
from pathlib import Path
import numpy as np
import torch

from .coupled_v6_service_learning import split,fold,case,Network,profiles,pack,replacement_grids,test_grids,feat,score,events
from .coupled_five_percent_frozen import roll_grids,lull
from .coupled_coverage_benchmark import prep,vec,Plan,forward,widths
from .coupled_reference import solve_reference
from .coupled_ood_compiled_both import block

def candidate(g,q,w,a):
    baseline,backup,lack=score(g,q,w,a,True,details=True)
    t=q[0].shape[-1]
    ctl=a.clamp(0,1)
    target=ctl.clone()
    best=baseline[:,2].clone()
    row=torch.arange(len(a))
    for z in range(2):
        peak=backup[:,z].argmax(1)
        # Charge before the binding emergency hour in the same zone.
        # The decoder keeps all terminal and power bounds.
        earliest=(peak-1).clamp(min=0)
        for k in range(18):
            v=ctl.clone()
            delta=(.12,.24,.4)[k%3]
            end=(peak+(k//9)).clamp(max=t-1)
            start=(earliest-(k//3)%3).clamp(min=0)
            v[row,6*t+z*t+start]+=delta
            v[row,6*t+z*t+end]-=delta
            v[row,4*t+z*t+end]+=.25
            v[row,8*t+z*t+end]+=(.14 if k%2 else 0.)
            # Favor using current renewables while allowing the thermal
            # control to maintain headroom on either side of the peak.
            v[row,2*z*t+end]+=(.10 if k%2 else -.10)
            v=v.clamp(0,1)
            zt,_,new_lack=score(g,q,w,v,True,details=True)
            good=(zt[:,2]<best-.04)&(zt[:,0]<=baseline[:,0]+.01)
            good&=(new_lack<=lack+1e-4).all((1,2))
            target=torch.where(good[:,None],v,target)
            best=torch.where(good,zt[:,2],best)
    return target,baseline[:,2]-best

def fit(m,groups,seed,epochs,enabled):
    rng=torch.Generator().manual_seed(seed)
    m.b.requires_grad_(False)
    opt=torch.optim.AdamW([{"params":m.core.parameters(),"lr":.00010},
                           {"params":m.c.parameters(),"lr":.00018}],weight_decay=.002)
    for _ in range(epochs):
        for j in torch.randperm(len(groups),generator=rng).tolist():
            g,q,X,w,base,ctl,target,benefit,stress=groups[j]
            for i in torch.randperm(len(X),generator=rng).split(64):
                _,a=m(X[i]); v=score(g,tuple(x[i] for x in q),w[i],a,True)
                obj=v[:,0]/1000.
                if stress:
                    obj=obj+.7*(v[:,1]-base[i,1]).clamp(min=0)+.7*(v[:,2]-base[i,2]).clamp(min=0)
                changes=(target[i]-ctl[i]).abs()>1.e-6
                objective=torch.where(changes,target[i] if enabled else ctl[i],ctl[i])
                replay=(a-objective).square()
                weight=torch.where(changes,20.+10.*benefit[i,None],5.)
                loss=(obj+ (weight*replay).mean(1)).mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
                opt.step()

def launch(root,out,seed,n,epochs,ckid):
    torch.set_num_threads(1)
    ck=torch.load(root/f"five_percent_polish_{ckid}.pt",weights_only=False)
    g=case(); far=test_grids(g)["far"]
    nb,nc=widths(g,profiles(seed,1,"normal")[0])
    fixed=Network(len(ck["mu"]),nb,nc)
    frozen=Network(len(ck["mu"]),nb,nc)
    state=ck["models"]["replay"]
    fixed.load_state_dict(split(state,0)); frozen.load_state_dict(split(state,1))
    groups=[]
    opportunities=[]
    for j in range(6):
        gg=g if j<2 else list(replacement_grids(far,seed+7))[j-2]
        xs=profiles(seed+j,128,"normal") if j<2 else tuple(events(seed+j,128,"front" if j<4 else "compound"))
        X=feat(gg,xs,ck); q=pack(xs)
        with torch.no_grad():
            b,_=fixed(X); _,a=frozen(X); w=b>=0; ctl=a.clamp(0,1)
            ref=score(gg,q,w,a,True)
            target,benefit=candidate(gg,q,w,a) if j>=2 else (ctl,torch.zeros(len(ctl)))
        groups.append((gg,q,X,w,ref,ctl,target,benefit,j>=2))
        opportunities.append((float((benefit>0).float().mean()),float(benefit.mean())))
    print("teacher opportunities",opportunities,flush=True)
    states={"replay":state}
    for name in ("identity","contracts"):
        m=Network(len(ck["mu"]),nb,nc); m.load_state_dict(frozen.state_dict())
        fit(m,groups,seed+20,epochs,name=="contracts"); states[name]=fold(fixed,m)
        print("trained",name,flush=True)
    torch.save(dict(mu=ck["mu"],sd=ck["sd"],models=states),out.with_suffix(".pt"))
    results={}
    new=roll_grids(g)
    for tag,gg,xs in [("normal",g,profiles(seed+100,n,"normal")),
                      ("severe",new[0],tuple(lull(seed+101,n,False))),
                      ("compound",new[1],tuple(lull(seed+102,n,True)))]:
        cmds={}
        for name,state in states.items():
            (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":state}))
            av=vec(gg).astype(float)
            cmds[name]=lambda x,u=u,c=c,w=w,mu=mu,sd=sd,av=av:Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))
        data=block(gg,xs,cmds,4,seed)
        assert all(np.array_equal(cmds["replay"](x).on,cmds[name](x).on) for name in ("identity","contracts") for x in xs)
        refs=[solve_reference(gg,x,mip_rel_gap=1e-8,time_limit=3.) for x in xs]
        assert all(r.plan is not None and r.lower>0 for r in refs)
        z=np.array([[r.upper,r.lower,r.plan.reserve_shortfall.sum(),r.plan.backup.sum()] for r in refs])
        data["ref"]=z.tolist()
        data["readout"]={}
        anchor=np.asarray([r["values"]["replay"] for r in data["days"]])
        for name in cmds:
            a=np.asarray([r["values"][name] for r in data["days"]])
            delta=100.*(a[:,0,None]/z[:,:2]-1.)
            diff=a-anchor
            idx=np.random.default_rng(seed).integers(0,n,(5000,n))
            boots=np.median(delta[idx],axis=1)
            data["readout"][name]=dict(median=np.median(delta,axis=0).tolist(),
                ci=np.quantile(boots,[.025,.975],axis=0).T.tolist(),service_mean=(a[:,1:]-z[:,2:]).mean(0).tolist(),
                vs_replay=diff.mean(0).tolist(),vs_replay_ci=np.quantile(diff[idx].mean(1),[.025,.975],axis=0).T.tolist(),
                both_service_no_worse=int(((diff[:,1:]<=1e-6).all(1)).sum()))
        results[tag]=data
        print(tag,{k:{key:j[key] for key in ("median","vs_replay","vs_replay_ci")} for k,j in data["readout"].items()},flush=True)
        out.write_text(json.dumps(dict(seed=seed,n=n,epochs=epochs,opportunities=opportunities,test=results),indent=2),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--ckid",type=int,required=True)
    p.add_argument("--n",type=int,default=80)
    p.add_argument("--epochs",type=int,default=48)
    a=p.parse_args()
    launch(a.root,a.out,a.seed,a.n,a.epochs,a.ckid)

