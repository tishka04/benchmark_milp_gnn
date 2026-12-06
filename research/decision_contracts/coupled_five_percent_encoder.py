"""Relearn the dispatch encoder while preserving the original hard decisions."""
import argparse,json
from pathlib import Path
import numpy as np
import torch

from .coupled_extreme_tail import Network,case,profiles,pack,replacement_grids,test_grids,feat,score,events
from .coupled_extreme_guarded import hard_grid,twin
from .coupled_coverage_benchmark import new_weather,prep,vec,Plan,forward,widths
from .coupled_ood_compiled_both import block
from .coupled_reference import solve_reference
from .coupled_domain_condition import mutate

def fold(anchor,dispatch):
    a=anchor.state_dict(); d=dispatch.state_dict()
    return {
        "core.0.weight":torch.cat((a["core.0.weight"],d["core.0.weight"])),
        "core.0.bias":torch.cat((a["core.0.bias"],d["core.0.bias"])),
        "core.2.weight":torch.block_diag(a["core.2.weight"],d["core.2.weight"]),
        "core.2.bias":torch.cat((a["core.2.bias"],d["core.2.bias"])),
        "b.weight":torch.cat((a["b.weight"],torch.zeros_like(d["b.weight"])),dim=1),
        "b.bias":a["b.bias"],
        "c.weight":torch.cat((torch.zeros_like(a["c.weight"]),d["c.weight"]),dim=1),
        "c.bias":d["c.bias"],
    }

def fit(anchor,m,groups,seed,epochs,adaptive,replay=0.):
    rng=torch.Generator().manual_seed(seed)
    m.b.requires_grad_(False)
    if not adaptive:m.core.requires_grad_(False)
    opt=torch.optim.AdamW([{"params":m.core.parameters(),"lr":.00018},
                           {"params":m.c.parameters(),"lr":.00038}],weight_decay=.002)
    for _ in range(epochs):
        for j in torch.randperm(len(groups),generator=rng).tolist():
            g,p,X,b,ref,ref_dispatch,stress=groups[j]
            for i in torch.randperm(len(X),generator=rng).split(64):
                _,a=m(X[i])
                val=score(g,tuple(x[i] for x in p),b[i],a,True)
                f=val[:,0]/1000.
                if stress:
                    excess=(val[:,1:3]-ref[i,1:3]).clamp(min=0)
                    f=f+1.25*excess[:,1]+1.0*excess[:,0]
                if stress and replay:
                    f=f+replay*(a-ref_dispatch[i]).square().mean(1)
                loss=f.mean()+.07*(a-a.detach().clamp(0,1)).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
                opt.step()

def launch(root,out,seed,n,epochs,ckid,coverage=False,polish=False):
    torch.set_num_threads(1)
    prefix="broader" if polish else "moves"
    ck=torch.load(root/f"five_percent_{prefix}_{ckid}.pt",weights_only=False)
    g=case(); far=test_grids(g)["far"]
    nb,nc=widths(g,profiles(seed,1,"normal")[0])
    base=Network(len(ck["mu"]),nb,nc)
    if polish:
        joint=ck["models"]["broader"]
        sz=joint["core.0.bias"].numel()//2
        def split_dispatch(index):
            t=slice(index*sz,(index+1)*sz)
            return {"core.0.weight":joint["core.0.weight"][t,:],
                    "core.0.bias":joint["core.0.bias"][t],
                    "core.2.weight":joint["core.2.weight"][t,t],
                    "core.2.bias":joint["core.2.bias"][t],
                    "b.weight":joint["b.weight"][:,:sz],"b.bias":joint["b.bias"],
                    "c.weight":joint["c.weight"][:,sz:],"c.bias":joint["c.bias"]}
        bit_state=split_dispatch(0)
        dispatch_state=split_dispatch(1)
        initial=joint
    else:
        initial=bit_state=dispatch_state=ck["models"]["moves"]
    base.load_state_dict(bit_state); base.eval()
    continuous=Network(len(ck["mu"]),nb,nc)
    continuous.load_state_dict(dispatch_state); continuous.eval()
    groups=[]
    for j in range(8):
        if j<4:
            gg=g
            xs=profiles(seed+j,192,"normal")
        else:
            gg=list(replacement_grids(far,seed+7))[j-4]
            xs=tuple(events(seed+j,128,("front" if j<6 else "compound")))
        X=feat(gg,xs,ck); q=pack(xs)
        with torch.no_grad():
            b,_=base(X); _,a=continuous(X); w=b>=0; ref=score(gg,q,w,a,True)
        groups.append((gg,q,X,w,ref,a,j>=4))
    variants={"head":groups,"separate":groups}
    if coverage or polish:
        rng=np.random.default_rng(seed+502)
        broader=groups[:4]
        for j in range(4,8):
            # Independently vary physical severity, and cover the transition
            # from ordinary to stressed rather than training only endpoints.
            v=rng.uniform(.88,1.10,(5,4))
            v[:4,0]=rng.uniform(.77,.98,4)
            v[:4,1]=rng.uniform(.46,.79,4)
            v[:4,2]=rng.uniform(.58,.93,4)
            v[4,0]=rng.uniform(.43,.72)
            v[4,1]=rng.uniform(1.42,2.18)
            gg=mutate(g,v)
            xs=list(events(seed+j,128,("front" if j<6 else "compound")))
            X=feat(gg,xs,ck); q=pack(xs)
            with torch.no_grad():
                b,_=base(X); _,a=continuous(X); w=b>=0; ref=score(gg,q,w,a,True)
            broader.append((gg,q,X,w,ref,a,True))
        variants={"matched":groups,"broader":broader}
        if polish:
            variants={"extra":broader,"replay":broader}
    states={"anchor":initial}
    for name,data in variants.items():
        m=Network(len(ck["mu"]),nb,nc)
        m.load_state_dict(dispatch_state)
        fit(base,m,data,seed+20,epochs,name!="head",replay=35. if name=="replay" else 0.)
        states[name]=fold(base,m) # identical inference size for the control
        print("trained",name,flush=True)
    torch.save(dict(mu=ck["mu"],sd=ck["sd"],models=states),out.with_suffix(".pt"))
    results={}
    if coverage or polish:
        far=mutate(g,[[.88,.53,.74,1.07],[.88,.68,.68,1.09],
                     [.92,.66,.68,1.12],[.90,.57,.72,1.03],[.49,1.93,1.,1.]])
    for tag,gg,xs in [("normal",g,profiles(seed+100,n,"normal")),
                      ("severe",far,tuple(new_weather(seed+101,n))),
                      ("compound",far if coverage else hard_grid(g),tuple(twin(seed+102,n)))]:
        cmds={}
        for name,state in states.items():
            (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":state}))
            av=vec(gg).astype(float)
            cmds[name]=lambda x,u=u,c=c,w=w,mu=mu,sd=sd,av=av:Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))
        data=block(gg,xs,cmds,4,seed)
        assert all(np.array_equal(cmds["anchor"](x).on,cmds[name](x).on) for name in variants for x in xs)
        refs=[solve_reference(gg,x,mip_rel_gap=1e-8,time_limit=3.) for x in xs]
        assert all(r.plan is not None and r.lower>0 for r in refs)
        z=np.array([[r.upper,r.lower,r.plan.reserve_shortfall.sum(),r.plan.backup.sum()] for r in refs])
        data["ref"]=z.tolist()
        data["median_gap"]={}
        for name in cmds:
            a=np.asarray([r["values"][name] for r in data["days"]])
            delta=100.*(a[:,0,None]/z[:,:2]-1.)
            boots=np.median(delta[np.random.default_rng(seed).integers(0,n,(5000,n))],axis=1)
            data["median_gap"][name]=dict(interval=np.median(delta,axis=0).tolist(),
                ci=np.quantile(boots,[.025,.975],axis=0).T.tolist(),service_mean=(a[:,1:]-z[:,2:]).mean(0).tolist())
        results[tag]=data
        print(tag,data["median_gap"],flush=True)
        out.write_text(json.dumps(dict(seed=seed,n=n,epochs=epochs,test=results),indent=2),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--ckid",type=int,required=True)
    p.add_argument("--n",type=int,default=64)
    p.add_argument("--epochs",type=int,default=60)
    p.add_argument("--coverage",action="store_true")
    p.add_argument("--polish",action="store_true")
    a=p.parse_args()
    launch(a.root,a.out,a.seed,a.n,a.epochs,a.ckid,a.coverage,a.polish)

