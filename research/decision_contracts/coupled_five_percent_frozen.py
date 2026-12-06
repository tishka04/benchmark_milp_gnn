"""Frozen, genuinely out-of-family validation of the 5% median gap."""
import argparse,json
from pathlib import Path
import numpy as np
import torch

from .coupled_coverage_benchmark import case,prep,vec,Plan,forward,profiles,Profile
from .coupled_domain_condition import mutate
from .coupled_ood_compiled_both import block
from .coupled_reference import solve_reference
from .coupled_extreme_counts import count

def grids(g):
    return [
        mutate(g,[[.90,.57,.72,1.07],[.86,.62,.83,1.15],
                  [.89,.57,.77,1.04],[.95,.62,.69,1.07],[.61,1.83,1.,1.]]),
        mutate(g,[[.87,.63,.77,1.10],[.92,.59,.78,1.11],
                  [.85,.61,.62,1.08],[.88,.57,.73,1.14],[.53,1.86,1.,1.]])]

def pulses(seed,n,compound):
    rng=np.random.default_rng(seed)
    tt=np.arange(8.)
    for j in range(n):
        low=rng.uniform(48,64,(2,1))
        swing=rng.uniform(6,15)
        tt0=rng.uniform(1,5)
        step=np.tanh((tt-tt0)/rng.uniform(.4,1.4))
        d=low+swing*np.stack((step,-step))+rng.normal(0,2.1,(2,8))
        r=rng.uniform(2,8,(2,1))+rng.uniform(6,22,(2,1))*np.maximum(0,np.cos((tt-3.5)*.49))
        r*=rng.uniform(.35,.8,(2,1))
        if compound:
            width=rng.uniform(.8,2.)
            # Shared evening load step, with different duration by zone.
            # Cloud corridor propagates across zones one to three hours apart.
            loc=int(rng.integers(2))
            centers=np.array([rng.uniform(1.,3.),rng.uniform(4.0,6.)])
            if loc==1: centers=centers[::-1].copy()
            cloud=np.exp(-.5*((tt-centers[:,None])/width)**2)
            r*=1.-rng.uniform(.68,.95,(2,1))*cloud
            d+=rng.uniform(8,21,(2,1))*np.stack([tt>=5-rng.integers(0,2),tt>=5-rng.integers(0,2)])
        yield Profile(f"frozen:{j}",d.clip(15),r.clip(0),rng.uniform(3,27,2))

def new_grids(g):
    return [
        mutate(g,[[.91,.54,.73,1.12],[.95,.73,.86,1.03],
                  [.89,.63,.77,1.09],[.86,.55,.69,1.14],[.58,1.76,1.,1.]]),
        mutate(g,[[.84,.69,.76,1.04],[.90,.57,.79,1.15],
                  [.96,.58,.67,1.09],[.92,.66,.82,1.11],[.62,1.89,1.,1.]])]

def ridges(seed,n,compound):
    rng=np.random.default_rng(seed)
    tt=np.arange(8.)
    for j in range(n):
        low=rng.uniform(48,64,(2,1))
        onset=rng.uniform(1.0,5.5)
        shared=rng.uniform(8.,18.)*np.exp(-.5*((tt-onset)/rng.uniform(1.3,2.1))**2)
        gradient=rng.normal(0.,2.8,(2,1))*(tt-3.5)
        d=low+shared+gradient+rng.normal(0,2.8,(2,8))
        r=rng.uniform(2,7,(2,1)) + rng.uniform(8,19,(2,1))*np.maximum(0.,1.-((tt-3.5)/3.2)**2)
        r*=rng.uniform(.30,.75,(2,1))
        if compound:
            # Persistent diagonal cold/wind block plus a short system-wide
            # second demand pulse; not the previous traveling-cloud family.
            z=int(rng.integers(2))
            r[z]*=rng.uniform(.12,.35)
            d[1-z]+=rng.uniform(10.,23.)*np.clip((tt-2.)/3.,0.,1.)
            d+=rng.uniform(5.,15.,(2,1))*np.exp(-.5*((tt-rng.uniform(5.5,7.2))/.72)**2)
        yield Profile(f"ridge:{j}",d.clip(15),r.clip(0),rng.uniform(1,29,2))

def roll_grids(g):
    return [
        mutate(g,[[.92,.59,.78,1.10],[.84,.61,.77,1.04],
                  [.89,.63,.83,1.14],[.92,.56,.71,1.06],[.55,1.81,1.,1.]]),
        mutate(g,[[.88,.59,.71,1.04],[.91,.54,.73,1.10],
                  [.91,.70,.84,1.08],[.85,.64,.74,1.12],[.59,1.88,1.,1.]])]

def lull(seed,n,compound):
    rng=np.random.default_rng(seed)
    tt=np.arange(8.)
    for j in range(n):
        low=rng.uniform(51,66,(2,1))
        onset=rng.uniform(1,5)
        pulse=np.exp(-.5*((tt-onset)/rng.uniform(.8,2.1))**2)
        d=low+rng.uniform(8,19,(2,1))*pulse+rng.normal(0,2.5,(2,8))
        r=rng.uniform(3,8,(2,1))+rng.uniform(8,16,(2,1))*np.maximum(0.,np.sin(np.pi*tt/8))
        r*=rng.uniform(.3,.72,(2,1))
        if compound:
            z=int(rng.integers(2))
            # Regional ramp followed by partial recovery, while both
            # renewable profiles experience a common, persistent lull.
            shape=np.minimum(np.maximum(0,(tt-onset)/1.8),np.maximum(0,(8-tt)/3.2))
            d[z]+=rng.uniform(16,28)*shape
            d[1-z]+=rng.uniform(10,18)*np.roll(shape,1)
            r[:,2:7]*=rng.uniform(.20,.54)
        yield Profile(f"lull:{j}",d.clip(15),r.clip(0),rng.uniform(2,28,2))

def service_grids(g):
    return [
        mutate(g,[[.90,.64,.78,1.05],[.88,.59,.79,1.10],
                  [.89,.66,.72,1.12],[.92,.55,.69,1.06],[.56,1.79,1.,1.]]),
        mutate(g,[[.91,.54,.79,1.06],[.90,.62,.75,1.13],
                  [.87,.58,.71,1.06],[.96,.68,.78,1.13],[.60,1.90,1.,1.]])]

def wave(seed,n,compound):
    rng=np.random.default_rng(seed)
    tt=np.arange(8.)
    for j in range(n):
        low=rng.uniform(48,66,(2,1))
        onset=rng.uniform(1,5)
        shape=np.maximum(0.,1.-abs(tt-onset)/rng.uniform(1.4,3.8))
        swing=rng.uniform(6.,17.,(2,1))*np.stack([shape,np.roll(shape,1)])
        d=low+swing+rng.normal(0,2.4,(2,8))
        r=rng.uniform(3,10,(2,1))+rng.uniform(7,18,(2,1))*np.maximum(0.,np.sin(np.pi*tt/8))
        r*=rng.uniform(.30,.70,(2,1))
        if compound:
            z=int(rng.integers(2))
            onset=int(rng.integers(1,4))
            r[z,onset:]*=rng.uniform(.1,.45)
            d[1-z,onset+1:]+=rng.uniform(11,24)
            d[z,onset:onset+2]+=rng.uniform(8,15)
        yield Profile(f"wave:{j}",d.clip(15),r.clip(0),rng.uniform(3,27,2))

def run(root,out,n,revision=False,polish=False,service=False):
    torch.set_num_threads(1)
    g=case()
    new=new_grids(g) if revision else grids(g)
    scenarios=ridges if revision else pulses
    result={}
    if service:
        new=service_grids(g)
        scenarios=wave
        seeds=((9161851,394801),(3327431,631095))
        stem="floor_guard"
        names=("replay","coverage","floor")
        frozen="floor"
    elif polish:
        new=roll_grids(g)
        scenarios=lull
        seeds=((7738269,127934),(6369133,118837))
        stem="polish"
        names=("anchor","extra","replay")
        frozen="replay"
    elif revision:
        seeds=((7693531,875502),(1629029,457723))
        stem="broader"
        names=("anchor","matched","broader")
        frozen="broader"
    else:
        seeds=((6567663,811897),(9249321,542683))
        stem="moves"
        names=("anchor","gradient","moves")
        frozen="moves"
    for i,(seed,model) in enumerate(seeds):
        prefix="v6" if service else "five_percent"
        ck=torch.load(root/f"{prefix}_{stem}_{model}.pt",weights_only=False)
        for tag,gg,xs in [("normal",g,profiles(seed+100,n,"normal")),
                          ("severe",new[i],tuple(scenarios(seed+101,n,False))),
                          ("compound",new[1-i],tuple(scenarios(seed+102,n,True)))]:
            cmds={}
            for name in names:
                state=ck["models"][name]
                (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":state}))
                av=vec(gg).astype(float)
                cmds[name]=lambda x,u=u,c=c,w=w,mu=mu,sd=sd,av=av:Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))
            b=block(gg,xs,cmds,4,seed)
            refs=[solve_reference(gg,x,time_limit=3.,mip_rel_gap=1e-8) for x in xs]
            assert all(r.plan is not None and r.lower>0 for r in refs)
            z=np.asarray([[r.upper,r.lower,r.plan.reserve_shortfall.sum(),r.plan.backup.sum()] for r in refs])
            rng=np.random.default_rng(seed+103); idx=rng.integers(0,n,(6000,n))
            b["ref"]=z.tolist()
            b["median_gap"]={}
            for name in cmds:
                v=np.asarray([r["values"][name] for r in b["days"]])
                gap=100.*(v[:,0,None]/z[:,:2]-1.)
                service_delta=v[:,1:]-z[:,2:]
                boots=np.median(gap[idx],axis=1)
                b["median_gap"][name]=dict(interval=np.median(gap,axis=0).tolist(),
                    ci=np.quantile(boots,[.025,.975],axis=0).T.tolist(),
                    abs_gap_mean=float(np.mean(v[:,0]-z[:,0])),
                    service_mean=service_delta.mean(0).tolist(),service_worse_count=(service_delta>1e-6).sum(0).tolist(),
                    rule_count=count(b,name))
            if service:
                anchor=np.asarray([r["values"]["replay"] for r in b["days"]])
                for name in names:
                    v=np.asarray([r["values"][name] for r in b["days"]])
                    dif=v-anchor
                    b["median_gap"][name]["vs_replay"]=dif.mean(0).tolist()
                    b["median_gap"][name]["vs_replay_ci"]=np.quantile(dif[idx].mean(1),[.025,.975],axis=0).T.tolist()
            result[f"{seed}:{tag}"]=b
            print(seed,tag,b["median_gap"][frozen],flush=True)
            out.write_text(json.dumps(dict(n=n,frozen_candidate=frozen,test=result),indent=2),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--revision",action="store_true")
    p.add_argument("--polish",action="store_true")
    p.add_argument("--service",action="store_true")
    a=p.parse_args()
    run(a.root,a.out,a.n,a.revision,a.polish,a.service)



