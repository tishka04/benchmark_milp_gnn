"""Frozen predictors against a compiled, independently verified deterministic frontier."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .coupled_compiled_baseline import parameters, proposals, trace
from .coupled_full_distill import Network, case, encode, features, physical
from .coupled_compiled_network import prep as prep_direct, infer as infer_direct
from .coupled_grid import Profile, decode, validate, widths
from .coupled_pilot import scenarios
from .wsp_compiled import compile_weights
from .wsp_exact_thermal import programmed_plan, write_thermal
from .wsp_learned_correction import Adapter

DEADLINES=(.25,.5,1.,2.,3.,5.,8.,12.)


def predict_profiles(seed,n,regime):
    rng=np.random.default_rng(seed)
    tt=np.arange(8.)
    for i in range(n):
        start=rng.uniform(3.,27.,2)
        midday=rng.uniform(2.5,4.5)
        front=rng.uniform(0.,8.)
        shape=np.exp(-((tt-front)/rng.uniform(.65,1.8))**2)
        sun=np.maximum(0.,1.-((tt-midday)/rng.uniform(2.0,4.5))**2)
        cloud=(1.-rng.uniform(.35,.8)*np.exp(-((tt-rng.uniform(0.,8.))/1.2)**2))
        d=rng.uniform(38.,64.,(2,1))+rng.normal(0.,2.8,(2,8))+rng.uniform(10.,28.,(2,1))*shape
        wind=rng.uniform(2.,11.,(2,1))+rng.normal(0.,2.,(2,8))
        r=wind+rng.uniform(12.,38.,(2,1))*sun*cloud
        if regime=="reconfigured":
            r[1]+=rng.uniform(8.,20.)*np.roll(sun,1)
            d[0]+=rng.uniform(6.,16.)*np.roll(shape,1)
        yield Profile(f"{regime}:{i}",d.clip(15.),r.clip(0.),start)


def fns(g,direct,hybrid):
    t=8
    head=compile_weights(g,t); th=write_thermal(g,t)
    ec=torch.load(direct/"model.pt",weights_only=False) # project-owned files
    ac=torch.load(hybrid/"model.pt",weights_only=False)
    nb,nc=4*t,(2*4+2+3*2)*t
    whole=Network(len(ec["mu"]),nb,nc)
    whole.load_state_dict(ec["models"]["outcome"])
    whole.eval()
    adapt=Adapter(len(ac["mu"]),nb,nc)
    adapt.load_state_dict(ac["adapter"])
    adapt.eval()
    def raw(x):
        return programmed_plan(g,x,head,th)
    def corrected(x):
        a,b,_=encode(g,x,raw(x),verify=False)
        fx=(features([x])[0]-ac["mu"])/ac["sd"]
        inp=torch.from_numpy(np.r_[fx,2*a-1,b].astype(np.float32))
        with torch.no_grad():
            bits,ctrl=adapt(inp)
        return decode(g,x,(bits.numpy()>=0).astype(int),ctrl.numpy().astype(float))
    def inference(x):
        return whole.plan(g,x,torch.from_numpy((features([x])[0]-ec["mu"])/ec["sd"]))
    loaded=prep_direct(g,ec)
    def native(x):
        return infer_direct(x,loaded)
    return {"direct":inference,"direct_compiled":native,"programmed":raw,"hybrid":corrected}


def block(g,profiles,funcs,repeats,seed):
    opts=proposals()
    pp=parameters(g)
    names=("compiled",*funcs)
    # Compile/warm all paths before any reported timing.
    for x in profiles[:3]:
        trace(g,x,opts,pp)
        for f in funcs.values():
            f(x)
    data=[]
    for x in profiles:
        record=[]
        vals={}
        for rep in range(repeats):
            times={}
            for j in range(len(names)):
                name=names[(j+rep)%len(names)]
                if name=="compiled":
                    a=trace(g,x,opts,pp)
                    times[name]=[h[0] for h in a]
                    if rep==0:
                        for _,mm,_,plans in a:
                            for q,m in zip(plans,mm,strict=True):
                                if not validate(g,x,q):
                                    raise AssertionError("Invalid compiled plan")
                                np.testing.assert_allclose(physical(g,q),m,atol=1.e-7,rtol=0.)
                        vals[name]=[h[1].tolist() for h in a]
                else:
                    t=perf_counter_ns()
                    q=funcs[name](x)
                    times[name]=[(perf_counter_ns()-t)/1.e6]
                    if rep==0:
                        if not validate(g,x,q):
                            raise AssertionError("Invalid network plan")
                        vals[name]=physical(g,q).tolist()
            record.append(times)
        if "direct_compiled" in vals:
            np.testing.assert_allclose(vals["direct"],vals["direct_compiled"],atol=.04,rtol=1.e-6)
        data.append(dict(id=x.id,values=vals,times=record))
    val_c=np.array([r["values"]["compiled"] for r in data])
    tm_c=np.array([[p["compiled"] for p in r["times"]] for r in data])
    qt=lambda a:np.quantile(a,[.5,.95],axis=(0,1)).T.tolist()
    result=dict(n=len(data),repeats=repeats,compiled_means=val_c.mean(0).tolist(),
                times={"compiled":qt(tm_c)},comp={},days=data)
    for name in funcs:
        tm=np.array([[p[name][0] for p in row["times"]] for row in data])
        val=np.array([row["values"][name] for row in data])
        result["times"][name]=qt(tm)
        scenarios_out=dict(full_mean=val.mean(0).tolist())
        for deadline in DEADLINES:
            k=(tm_c<=deadline).sum(2)-1
            r_ok=k>=0
            ok=tm<=deadline
            i,j=np.nonzero(r_ok&ok)
            z=dict(completion=[float(r_ok.mean()),float(ok.mean())],paired_calls=len(i))
            for index,tag in [(0,"cost"),(1,"service")]:
                if not len(i):
                    continue
                dd=val[i]-val_c[i,k[i,j],index]
                days=np.unique(i)
                paired=np.vstack([dd[i==q,:].mean(0) for q in days])
                rng=np.random.default_rng(seed+index)
                boots=paired[rng.integers(0,len(paired),(5000,len(paired)))].mean(1)
                z[tag]=dict(n=len(paired),delta=paired.mean(0).tolist(),
                            ci=np.quantile(boots,[.025,.975],axis=0).T.tolist())
            scenarios_out[deadline]=z
        result["comp"][name]=scenarios_out
    return result


def run(seed,out,direct,hybrid,n,r):
    torch.set_num_threads(1)
    g=case()
    changed=replace(g,plants=tuple(replace(p,capacity=p.capacity*(.93 if i%2==0 else .96),
                                          up=p.up*.82,down=p.down*.92)
                                   for i,p in enumerate(g.plants)),lines=((0,1,g.lines[0][2]*.75),),
                    reserve_fraction=.125)
    result=dict(seed=seed,n=n,repeats=r,order=["cost","reserve_deficit","backup"],streams={},
                design="Same checkpoints, no adaptation, held-out correlated front, and additionally physical rerating.")
    for i,regime in enumerate(("within","front","reconfigured")):
        gg=changed if regime=="reconfigured" else g
        ss=seed+i*8137
        xs=(scenarios(2,8,n,np.random.SeedSequence(ss),"within") if regime=="within"
            else tuple(predict_profiles(ss,n,regime)))
        q=block(gg,xs,fns(gg,direct,hybrid),r,ss)
        result["streams"][regime]=q
        print(regime,json.dumps({"times":q["times"],"compiled":q["compiled_means"][-1],
                 **{k:{"full_mean":v["full_mean"],"2ms":v[2.]} for k,v in q["comp"].items()}}),flush=True)
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--direct",type=Path,required=True)
    p.add_argument("--hybrid",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--n",type=int,default=80)
    p.add_argument("--repeats",type=int,default=7)
    a=p.parse_args()
    run(a.seed,a.out,a.direct,a.hybrid,a.n,a.repeats)


