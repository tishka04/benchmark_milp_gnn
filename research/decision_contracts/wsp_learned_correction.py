"""Learn bounded direct action residuals from an exactly programmed WSP start."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn

from .coupled_full_distill import case, encode, features, physical
from .coupled_full_outcome import mean_score, pack, score, train, replay
from .coupled_grid import decode, validate, widths
from .coupled_pilot import scenarios
from .wsp_compiled import compile_weights
from .wsp_exact_thermal import programmed_plan, write_thermal

LIMITS=(.5,1.,1.5,2.,3.,5.,8.,12.)


class Adapter(nn.Module):
    """Fixed authored base branch and zero initial correction tiles."""
    def __init__(self,nf,nb,nc):
        super().__init__()
        self.nf,self.nb,self.nc=nf,nb,nc
        self.hidden=nn.Sequential(nn.Linear(nf+nb+nc,128),nn.Tanh(),
                                  nn.Linear(128,128),nn.Tanh())
        self.action=nn.Linear(128,nb+nc)
        nn.init.zeros_(self.action.weight)
        nn.init.zeros_(self.action.bias)

    def forward(self,p):
        base=p[...,self.nf:]
        delta=self.action(self.hidden(p))
        b=.45*base[...,:self.nb]+1.5*delta[...,:self.nb].tanh()
        a=base[...,self.nb:]+.40*delta[...,self.nb:].tanh()
        return b,a


def run(seed,out,ntrain,nval,ntest,epochs,repeats):
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    g=case();t=8
    head=compile_weights(g,t); th=write_thermal(g,t)
    tr,va,te=np.random.SeedSequence(seed).spawn(3)
    dev=scenarios(2,t,ntrain,tr,"train")
    val=scenarios(2,t,nval,va,"val")
    test=scenarios(2,t,ntest,te,"test")
    nf=features(dev).shape[1]
    nb,nc=widths(g,val[0])
    ff=features(dev);mu=ff.mean(0);sd=np.maximum(ff.std(0),.5)
    def f(x,q,verify):
        b,a,_=encode(g,x,q,verify=verify)
        return torch.from_numpy(np.r_[(features([x])[0]-mu)/sd,2*b-1,a].astype(np.float32))
    def matrix(xs):
        qs=[programmed_plan(g,x,head,th) for x in xs]
        return torch.stack([f(x,q,True) for x,q in zip(xs,qs,strict=True)]),qs
    tx,train_wsp=matrix(dev); vx,val_wsp=matrix(val)
    vp,tp,ep=map(pack,(val,dev,test))
    start=Adapter(nf,nb,nc)
    init=mean_score(g,vp,vx,start)
    val_anchor=np.mean([physical(g,q) for q in val_wsp],0)
    np.testing.assert_allclose(init,val_anchor,atol=.035,rtol=1.e-6)
    choice=[]
    def select(m,e,extra):
        vals=mean_score(g,vp,vx,m)
        damage=np.maximum(0,vals[1:]-val_anchor[1:]-1e-2)@[160.,320.]
        choice.append((bool(damage>0),damage,vals[0],deepcopy(m),e,extra,vals))
    for j,extra in enumerate(((60.,80.),(180.,420.))):
        net=deepcopy(start)
        for stage in range(3):
            k=(epochs*(stage+1))//3-(epochs*stage)//3
            train(net,g,tp,tx,k,seed+j*901+stage,.0007,extra)
            select(net,(epochs*(stage+1))//3,extra)
    best=min(choice,key=lambda z:z[:3])
    model=best[3].eval()
    def raw(x):
        return programmed_plan(g,x,head,th)
    def correction(x):
        q=raw(x)
        inp=f(x,q,False)
        with torch.no_grad():
            b,a=model(inp)
        return decode(g,x,(b.numpy()>=0).astype(int),a.numpy().astype(float))
    methods=(raw,correction)
    for x in test[:4]:
        for m in methods:
            m(x)
    day=[]; measurements=[]; masks=[]
    for x in test:
        time=[]
        qq=[None,None]
        for j in range(repeats):
            ts=[None,None]
            for i in [j%2,(j+1)%2]:
                s=perf_counter_ns()
                q=methods[i](x)
                ts[i]=(perf_counter_ns()-s)/1.e6
                if j==0:
                    if not validate(g,x,q):
                        raise RuntimeError("Independent physical constraints failed")
                    qq[i]=q
            time.append(ts)
        day.append([physical(g,q).tolist() for q in qq])
        measurements.append(time)
        masks.append(not np.array_equal(qq[0].on,qq[1].on))
    tt,dd=np.asarray(measurements),np.asarray(day)
    deltas=dd[:,1]-dd[:,0]
    rng=np.random.default_rng(seed+713)
    def pair(values):
        if not len(values):
            return {}
        boots=values[rng.integers(0,len(values),(4000,len(values)))].mean(1)
        return dict(n=len(values),delta=values.mean(0).tolist(),
                    ci95=np.quantile(boots,[.025,.975],axis=0).T.tolist())
    result=dict(seed=seed,n=ntest,train=ntrain,val=nval,val_programmed=val_anchor.tolist(),
                val_refined=best[-1].tolist(),steps=best[4],penalties=best[5],
                means=dd.mean(0).tolist(),paired_quality=pair(deltas),
                changed_binary_days=int(sum(masks)),
                times_ms=np.quantile(tt,[.5,.95],axis=(0,1)).T.tolist(),budgets={},
                score_order=["cost","reserve_deficit","backup"],days=day)
    for ms in LIMITS:
        ok=tt<=ms
        select_day=np.any(ok.all(2),axis=1)
        result["budgets"][ms]=dict(completion=ok.mean((0,1)).tolist(),**pair(deltas[select_day]))
    torch.save(dict(mu=mu,sd=sd,adapter=model.state_dict()),out/"model.pt")
    (out/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="days"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--train",type=int,default=256)
    p.add_argument("--val",type=int,default=64)
    p.add_argument("--test", type=int, default=96)
    p.add_argument("--epochs",type=int,default=24)
    p.add_argument("--repeat",type=int,default=5)
    a=p.parse_args()
    run(a.seed,a.out,a.train,a.val,a.test,a.epochs,a.repeat)

