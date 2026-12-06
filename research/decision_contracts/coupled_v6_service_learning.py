"""Control emergency supply without learning to discard local reserves."""
import argparse,json
from pathlib import Path
import numpy as np
import torch

from .coupled_five_percent_encoder import fold
from .coupled_five_percent_frozen import roll_grids,lull
from .coupled_extreme_tail import Network,case,profiles,pack,replacement_grids,test_grids,feat,score,events
from .coupled_coverage_benchmark import prep,vec,Plan,forward,widths
from .coupled_reference import solve_reference
from .coupled_ood_compiled_both import block
from .coupled_domain_condition import mutate

def split(state,branch):
    w=state["core.0.bias"].numel()//2
    t=slice(branch*w,(branch+1)*w)
    return {k:x for k,x in (
        ("core.0.weight",state["core.0.weight"][t,:]),
        ("core.0.bias",state["core.0.bias"][t]),
        ("core.2.weight",state["core.2.weight"][t,t]),
        ("core.2.bias",state["core.2.bias"][t]),
        ("b.weight",state["b.weight"][:,:w]),("b.bias",state["b.bias"]),
        ("c.weight",state["c.weight"][:,w:]),("c.bias",state["c.bias"]))}

def fit(m,groups,seed,epochs,guard,co_design=False,floor_guard=False):
    rng=torch.Generator().manual_seed(seed)
    m.b.requires_grad_(False)
    opt=torch.optim.AdamW([{"params":m.core.parameters(),"lr":.00010},
                           {"params":m.c.parameters(),"lr":.00018}],weight_decay=.002)
    for _ in range(epochs):
        for j in torch.randperm(len(groups),generator=rng).tolist():
            g,p,X,w,base,hr,stress,ctl=groups[j]
            for i in torch.randperm(len(X),generator=rng).split(64):
                _,a=m(X[i]); v,backup,lack=score(g,tuple(x[i] for x in p),w[i],a,True,details=True,co_design=co_design)
                price=v[:,0]/1000.
                if stress:
                    worst=backup.amax((1,2))
                    obj=price+1.6*v[:,2]+.35*worst+.8*v[:,1]
                    if floor_guard:
                        # Align the update with the intrinsic reserve
                        # floor left by the energy plan, not reserve commands.
                        floor_excess=(v[:,3]-base[i,3]).clamp(min=0)
                        obj=obj+5.*floor_excess+.15*floor_excess.square()
                    if guard:
                        # Both thresholds are from the frozen replay policy,
                        # never derived from an offline solver run.
                        reserve_excess=(lack-hr[i]).clamp(min=0)
                        cost_excess=((v[:,0]-1.005*base[i,0])/1000.).clamp(min=0)
                        obj=obj+3.*cost_excess+3.5*reserve_excess.sum((1,2))+.4*reserve_excess.amax((1,2))
                else:
                    obj=price+30.*(a-ctl[i]).square().mean(1)
                loss=obj.mean()+.07*(a-a.detach().clamp(0,1)).square().mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
                opt.step()

def surgery(model,groups,seed,epochs,guard):
    rng=torch.Generator().manual_seed(seed)
    par=list(model.core.parameters())+list(model.c.parameters())
    def vec(loss,keep):
        vals=torch.autograd.grad(loss,par,retain_graph=keep)
        return torch.cat([x.reshape(-1) for x in vals])
    def norm(a):
        return a/(a.norm()+1e-8)
    for _ in range(epochs):
        for j in torch.randperm(len(groups),generator=rng).tolist():
            g,p,X,w,base,hr,stress,ctl=groups[j]
            for i in torch.randperm(len(X),generator=rng).split(64):
                _,a=model(X[i])
                val,back,lack=score(g,tuple(x[i] for x in p),w[i],a,True,details=True)
                price=val[:,0]/1000.
                if stress:
                    # Equal backward-call budget for both variants.
                    cp=norm(vec(price.mean(),True))
                    rv=norm(vec((val[:,1]+.3*(lack-hr[i]).clamp(min=0).sum((1,2))).mean(),True))
                    em=norm(vec((val[:,2]+.3*back.amax((1,2))).mean(),False))
                    d=em+.25*(cp+rv)
                    if floor_guard:
                        # Align the update with the intrinsic reserve
                        # floor left by the energy plan, not reserve commands.
                        floor_excess=(v[:,3]-base[i,3]).clamp(min=0)
                        obj=obj+5.*floor_excess+.15*floor_excess.square()
                    if guard:
                        # Euclidean projection onto two first-order
                        # non-deterioration halfspaces; 0 is feasible.
                        gs=torch.stack((cp,rv)); q=gs@d
                        cand=[torch.zeros_like(d), d, d-q[0].clamp(max=0)*cp,
                              d-q[1].clamp(max=0)*rv]
                        gram=gs@gs.T
                        if torch.linalg.det(gram)>1.e-7:
                            cand.append(d-gs.T@torch.linalg.solve(gram,q))
                        c=torch.stack(cand)
                        ok=(c@gs.T>=-1.e-6).all(1)
                        choose=(c-d).square().sum(1).masked_fill(~ok,float("inf")).argmin()
                        d=c[choose]
                else:
                    d=norm(vec((price+70.*(a-ctl[i]).square().mean(1)).mean(),False))
                with torch.no_grad():
                    off=0
                    for q in par:
                        n=q.numel()
                        q.add_(d[off:off+n].reshape(q.shape),alpha=-.008)
                        off+=n

def launch(root,out,seed,n,epochs,ckid,structural=False,projection=False,coverage=False,floor_guard=False):
    torch.set_num_threads(1)
    ck=torch.load(root/f"five_percent_polish_{ckid}.pt",weights_only=False)
    g=case(); far=test_grids(g)["far"]
    nb,nc=widths(g,profiles(seed,1,"normal")[0])
    fixed=Network(len(ck["mu"]),nb,nc)
    frozen=Network(len(ck["mu"]),nb,nc)
    state=ck["models"]["replay"]
    fixed.load_state_dict(split(state,0)); frozen.load_state_dict(split(state,1))
    groups=[]
    wide=[]
    physical=np.random.default_rng(seed+569)
    for j in range(6):
        gg=g if j<2 else list(replacement_grids(far,seed+7))[j-2]
        xs=profiles(seed+j,128,"normal") if j<2 else tuple(events(seed+j,128,"front" if j<4 else "compound"))
        X=feat(gg,xs,ck); q=pack(xs)
        with torch.no_grad():
            b,_=fixed(X); _,a=frozen(X); w=b>=0
            ref,_,hr=score(gg,q,w,a,True,details=True)
        groups.append((gg,q,X,w,ref,hr,j>=2,a))
        if coverage and j>=2:
            m=physical.uniform(.88,1.10,(5,4))
            m[:4,0]=physical.uniform(.77,.98,4)
            m[:4,1]=physical.uniform(.48,.81,4)
            m[:4,2]=physical.uniform(.61,.96,4)
            m[4,0]=physical.uniform(.43,.75)
            m[4,1]=physical.uniform(1.40,2.13)
            gw=mutate(g,m)
            xw=feat(gw,xs,ck)
            with torch.no_grad():
                bw,_=fixed(xw); _,aw=frozen(xw); ww=bw>=0
                vw,_,rw=score(gw,q,ww,aw,True,details=True)
            wide.append((gw,q,xw,ww,vw,rw,True,aw))
    states={"replay":state}
    arms=("guarded","codesign") if structural else ("weighted","guarded")
    if projection: arms=("common","projected")
    if coverage: arms=("matched","coverage")
    if floor_guard: arms=("coverage","floor")
    for name in arms:
        m=Network(len(ck["mu"]),nb,nc); m.load_state_dict(frozen.state_dict())
        if projection:
            surgery(m,groups,seed+20,epochs,name=="projected")
        else:
            selected=groups[:2]+wide if name in ("coverage","floor") else groups
            fit(m,selected,seed+20,epochs,name in ("guarded","codesign"),co_design=name=="codesign",floor_guard=name=="floor")
        states[name]=fold(fixed,m)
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
            cmds[name]=lambda x,u=u,c=c,w=w,mu=mu,sd=sd,av=av,e=name=="codesign":Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True,e))
        data=block(gg,xs,cmds,4,seed)
        assert all(np.array_equal(cmds["replay"](x).on,cmds[name](x).on) for name in arms for x in xs)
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
            meanboots=np.mean(diff[idx],axis=1)
            data["readout"][name]=dict(median=np.median(delta,axis=0).tolist(),
                ci=np.quantile(boots,[.025,.975],axis=0).T.tolist(),service_mean=(a[:,1:]-z[:,2:]).mean(0).tolist(),
                vs_replay=diff.mean(0).tolist(),vs_replay_ci=np.quantile(meanboots,[.025,.975],axis=0).T.tolist(),
                both_service_no_worse=int(((diff[:,1:]<=1e-6).all(1)).sum()))
        results[tag]=data
        print(tag,{k:{key:j[key] for key in ("median","vs_replay","vs_replay_ci")} for k,j in data["readout"].items()},flush=True)
        out.write_text(json.dumps(dict(seed=seed,n=n,epochs=epochs,test=results),indent=2),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--ckid",type=int,required=True)
    p.add_argument("--n",type=int,default=80)
    p.add_argument("--epochs",type=int,default=48)
    p.add_argument("--structural",action="store_true")
    p.add_argument("--projection",action="store_true")
    p.add_argument("--coverage",action="store_true")
    p.add_argument("--floor_guard",action="store_true")
    a=p.parse_args()
    launch(a.root,a.out,a.seed,a.n,a.epochs,a.ckid,a.structural,a.projection,a.coverage or a.floor_guard,a.floor_guard)

