"""Direct learning of feasible inventory trajectories with on/off and energy flows fixed.

The common multicycle rule sets both the thermal commitments and intertie
energy flows. Its continuous storage/DR trajectories initialize both arms.
The model's deviations are trained on the same arithmetic ramp/dispatch/reserve
accounting used to score them; no solver, labels or candidate rescore at inference.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .coupled_anticipatory import neutral, flex_controls
from .coupled_grid import line_imports, slices, validate, widths
from .coupled_multicycle import options_plan
from .coupled_network_merit import reserve_controls
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid, metrics
from .coupled_reserve_headroom import transfer_grid, stress_profiles

OPTIONS=((1,8,1.),(2,8,1.),(4,8,1.))
KEYS=("cost","reserve","backup")


def pack(g,profiles,option,contexts=None):
    if contexts is None:
        contexts=[neutral(g,x) for x in profiles]
    ref=[options_plan(g,x,u,option,fixed_anchor_commitment=True)
         for x,u in zip(profiles,contexts,strict=True)]
    def f(values):
        return torch.as_tensor(np.asarray(values),dtype=torch.float32)
    return dict(x=profiles, ref=ref, demand=f([x.demand for x in profiles]),
                renewable=f([x.renewable for x in profiles]),
                start=f([x.start_soc for x in profiles]),
                soc=f([p.soc for p in ref]), debt=f([p.debt for p in ref]),
                on=f([p.on for p in ref]), flow=f([p.flow for p in ref]),
                imports=f([line_imports(g,p.flow,x.T) for p,x in zip(ref,profiles,strict=True)]),
                price=f([u[3] for u in contexts]),
                backup=f([p.backup for p in ref]), reserve=f([p.reserve_shortfall for p in ref]))


def features(g,b):
    d,r=b["demand"],b["renewable"]
    count,t=d.shape[0],d.shape[-1]
    on=b["on"].reshape(count,g.zones,2,t)
    time=torch.arange(t).reshape(1,1,t)*2*torch.pi/t
    channel=(d/80,r/60,(d-r)/80,b["price"]/150,b["imports"]/25,
             b["backup"]/15,b["reserve"]/10,b["soc"][...,:-1]/g.battery_energy,
             b["debt"][...,:-1]/g.dr_backlog,on[:,:,0],on[:,:,1],
             time.sin().expand_as(d),time.cos().expand_as(d),
             (d.sum(1,keepdim=True)/g.zones/80).expand_as(d),
             (r.sum(1,keepdim=True)/g.zones/60).expand_as(d))
    return torch.stack(channel,dim=-1)


class Policy(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.inp=nn.Linear(15,width)
        self.conv=nn.Conv1d(width,width,5,padding=2)
        self.out=nn.Linear(3*width,2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,x):
        n,z,t,_=x.shape
        y=self.inp(x).tanh()
        q=self.conv(y.reshape(n*z,t,-1).transpose(1,2)).transpose(1,2).reshape(n,z,t,-1).tanh()
        a=y.mean(2,keepdim=True).expand_as(y)
        c=y.mean(1,keepdim=True).expand_as(y)
        return self.out(torch.cat([q,a,c],dim=-1)).tanh()


def states(g,b,action):
    d=b["demand"]
    start=b["start"]
    s=start
    h=torch.zeros_like(start)
    soc=[s]; debt=[h]
    up=g.battery_power*g.eta
    down=g.battery_power/g.eta
    inc=(.3*d).clamp(max=g.dr_cap)
    for k in range(d.shape[-1]-1):
        left=d.shape[-1]-k-1
        slo=torch.maximum((s-down).clamp(min=0),start-left*up)
        shi=torch.minimum((s+up).clamp(max=g.battery_energy),start+left*down)
        hlo=(h-g.dr_recovery).clamp(min=0)
        hhi=(h+inc[:,:,k]).clamp(max=min(g.dr_backlog,left*g.dr_recovery))
        s=(b["soc"][:,:,k+1]+up*action[:,:,k,0]).clamp(min=slo,max=shi)
        h=(b["debt"][:,:,k+1]+g.dr_cap*action[:,:,k,1]).clamp(min=hlo,max=hhi)
        soc.append(s); debt.append(h)
    return torch.stack(soc+[start],-1),torch.stack(debt+[torch.zeros_like(start)],-1)


def tensor_score(g,b,soc,debt):
    on,d,r,imports,flow=(b[k] for k in ("on","demand","renewable","imports","flow"))
    cap=d.new_tensor([p.capacity for p in g.plants])
    fuel=d.new_tensor([p.fuel for p in g.plants])
    up=d.new_tensor([p.up for p in g.plants])
    down=d.new_tensor([p.down for p in g.plants])
    team=[sorted([i for i,p in enumerate(g.plants) if p.zone==z],
                 key=lambda i:(g.plants[i].fuel,i)) for z in range(g.zones)]
    t=d.shape[-1]
    bound=[]
    reach=(cap/down).ceil().expand_as(on[:,:,0])
    for k in range(t-1,-1,-1):
        reach=torch.where(on[:,:,k]>0,reach+1,0.)
        bound.append(torch.minimum(reach*down,cap))
    ds=soc.diff(dim=-1); dh=debt.diff(dim=-1)
    net=d+ds.clamp(min=0)/g.eta+ds.clamp(max=0)*g.eta-dh-imports
    prev=torch.zeros_like(on[:,:,0])
    output=[]
    for k in range(t):
        lo=(prev-down).clamp(min=0)
        hi=torch.maximum(lo,torch.minimum(prev+up,bound[-1-k]))
        p=list(lo.unbind(1))
        for z,order in enumerate(team):
            rest=(net[:,z,k]-r[:,z,k]-lo[:,order].sum(1)).clamp(min=0)
            for i in order:
                extra=torch.minimum(rest,hi[:,i]-lo[:,i])
                p[i]=p[i]+extra
                rest=rest-extra
        prev=torch.stack(p,dim=1)
        output.append(prev)
    p=torch.stack(output,-1)
    generation=torch.stack([p[:,order].sum(1) for order in team],dim=1)
    needed=net-generation
    backup=(needed-r).clamp(min=0).sum((1,2))
    spill=(-needed).clamp(min=0).sum((1,2))
    avail=torch.minimum((cap[:,None]*on-p).clamp(min=0),up[:,None]*g.reserve_window)
    loc=torch.stack([avail[:,order].sum(1) for order in team],dim=1)
    goal=d*g.reserve_fraction
    want=list((goal-loc).clamp(min=0).unbind(1))
    excess=list((loc-goal).clamp(min=0).unbind(1))
    for j,(a,b_,limit) in enumerate(g.lines):
        rem=(limit-flow[:,j].abs()).clamp(min=0)
        for src,dst in ((a,b_),(b_,a)):
            move=torch.minimum(torch.minimum(rem,want[dst]),excess[src])
            rem=rem-move
            want[dst]=want[dst]-move
            excess[src]=excess[src]-move
    reserve=torch.stack(want,1).sum((1,2))
    cost=(p*fuel[:,None]).sum((1,2))+g.dr_price*dh.clamp(min=0).sum((1,2)) \
        +g.backup_price*backup+g.spill_price*spill \
        +g.reserve_shortfall_price*reserve+g.reserve_price*(goal.sum((1,2))-reserve)
    return torch.stack([cost,reserve,backup],-1)


def evaluate(g,b,soc,debt):
    rows=[]
    for x,ref,s,h in zip(b["x"],b["ref"],soc,debt,strict=True):
        # Float32 trajectory outputs can be a few ulps outside the exact
        # reachable box. flex_controls maps to the exact float64 bounds.
        ctl=np.full(widths(g,x)[1],.5)
        sl=slices(g,x.T)
        ctl[sl[1]]=1.
        ctl[sl[4]]=(.5+.5*ref.flow/np.asarray([l[2] for l in g.lines])[:,None]).ravel()
        q=reserve_controls(g,x,ref.on.ravel(),flex_controls(g,x,ctl,s,h))
        if not (validate(g,x,q) and np.array_equal(q.on,ref.on)
                and np.allclose(q.flow,ref.flow,atol=1e-8,rtol=0.)
                and np.allclose(q.soc,s,atol=3e-5,rtol=0.)
                and np.allclose(q.debt,h,atol=3e-5,rtol=0.)):
            raise RuntimeError("Fixed decisions or trajectory failed physical replay")
        row=metrics(g,x,q)
        rows.append([row[k] for k in KEYS])
    return np.asarray(rows)


def expected(g,b):
    rows=[metrics(g,x,p) for x,p in zip(b["x"],b["ref"],strict=True)]
    return np.array([[r[k] for k in KEYS] for r in rows])


def fixed(g,b):
    return np.array([sum(pl.online*ref.on[i].sum()+
                         pl.startup*np.count_nonzero(np.diff(ref.on[i],prepend=0)==1)
                         for i,pl in enumerate(g.plants)) for ref in b["ref"]])


def checks(g,b):
    soc,debt=states(g,b,torch.zeros((*b["demand"].shape,2)))
    target=expected(g,b)
    arr=tensor_score(g,b,soc,debt).detach().numpy()
    arr[:,0]+=fixed(g,b)
    np.testing.assert_allclose(arr,target,rtol=1e-6,atol=.035)
    np.testing.assert_allclose(evaluate(g,b,soc.numpy(),debt.numpy()),target,rtol=1e-6,atol=.035)


def run(seed,out,ntrain,nval,ntest,epochs,transfer):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    out.mkdir(parents=True,exist_ok=False)
    g=grid()
    tr,va,te,ts=np.random.SeedSequence(seed).spawn(4)
    training=scenarios(3,24,ntrain,tr,"train")
    validation=scenarios(3,24,nval,va,"val")
    testing=scenarios(3,24,ntest,te,"test")
    contexts=[neutral(g,x) for x in training]
    bank=[pack(g,training,opt,contexts) for opt in OPTIONS]
    scores=[expected(g,b).mean(0) for b in bank]
    option=OPTIONS[min(range(len(bank)),key=lambda i:
                       (np.any(scores[i][1:]>scores[0][1:]+1e-8),scores[i][0]))]
    train=bank[OPTIONS.index(option)]
    val=pack(g,validation,option)
    checks(g,val)
    tx=features(g,train); vx=features(g,val)
    v0=tensor_score(g,val,val["soc"],val["debt"])
    valid=[]
    for extra in ((0.,0.),(100.,150.)):
        torch.manual_seed(seed)
        model=Policy()
        opt=torch.optim.Adam(model.parameters(),lr=.002)
        for e in range(epochs):
            for ix in torch.randperm(ntrain).split(24):
                mini={k:v[ix] for k,v in train.items() if isinstance(v,torch.Tensor)}
                u=model(tx[ix])
                s,h=states(g,mini,u)
                score=tensor_score(g,mini,s,h)
                loss=((score[:,0]+extra[0]*score[:,1]+extra[1]*score[:,2]).mean()/1000
                      +.02*u.square().mean())
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),3.)
                opt.step()
            if (e+1)%3==0 or e+1==epochs:
                with torch.no_grad():
                    s,h=states(g,val,model(vx))
                    dd=(tensor_score(g,val,s,h)-v0).mean(0).numpy()
                valid.append((dd,extra,e+1,{k:v.detach().clone() for k,v in model.state_dict().items()}))
    best=min(valid,key=lambda v:(np.any(v[0][1:]>0.001),v[0][0]))
    model.load_state_dict(best[3])
    torch.save(dict(state_dict=model.state_dict(),option=option,extra=best[1],epoch=best[2]),out/"model.pt")

    def report(g,x):
        x=list(x)
        before=perf_counter()
        b=pack(g,x,option)
        wall_base=perf_counter()-before
        base=expected(g,b)
        checks(g,b)
        before=perf_counter()
        with torch.no_grad():
            s,h=states(g,b,model(features(g,b)))
            pred=tensor_score(g,b,s,h).numpy()
        learned=evaluate(g,b,s.numpy(),h.numpy())
        wall_add=perf_counter()-before
        pred[:,0]+=fixed(g,b)
        np.testing.assert_allclose(pred,learned,rtol=1e-6,atol=.035)
        delta=learned-base
        rng=np.random.default_rng(seed+17)
        boots=delta[rng.integers(0,len(x),(4000,len(x)))].mean(1)
        return dict(n=len(x),base=dict(zip(KEYS,base.mean(0).tolist())),
            learned=dict(zip(KEYS,learned.mean(0).tolist())),
            delta=dict(zip(KEYS,delta.mean(0).tolist())),
            ci95=dict(zip(KEYS,np.quantile(boots,[.025,.975],axis=0).T.tolist())),
            heuristic_runtime_s=wall_base,neural_plus_replay_runtime_s=wall_add,
            improved_cost_days=int((delta[:,0]<-.01).sum()),
            days=[dict(id=q.id,base=p.tolist(),learned=l.tolist())
                  for q,p,l in zip(x,base,learned,strict=True)])
    result=dict(seed=seed,train=ntrain,val=nval,option=option,train_scores=[a.tolist() for a in scores],
                validation_delta=best[0].tolist(),validation_epoch=best[2],penalty=best[1],
                test=report(g,testing))
    if transfer:
        transfer_g=transfer_grid(5)
        result["transfer"]=report(transfer_g,stress_profiles(transfer_g,ntest,ts))
    (out/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:({i:j for i,j in v.items() if i!="days"} if k in ("test","transfer") else v)
                      for k,v in result.items()}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--train",type=int,default=96)
    p.add_argument("--val",type=int,default=32)
    p.add_argument("--test",type=int,default=64)
    p.add_argument("--epochs",type=int,default=15)
    p.add_argument("--transfer",action="store_true")
    a=p.parse_args()
    run(a.seed,a.out,a.train,a.val,a.test,a.epochs,a.transfer)

