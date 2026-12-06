"""Exact batched physical score for full direct policy, hard commitments only."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn

from .coupled_full_distill import Network, case, features, physical, teacher
from .coupled_grid import decode, slices, validate, widths
from .coupled_pilot import scenarios
from .coupled_residual_pilot import reference_commands


def hard_commit(g,raw):
    """Match latch rule using boolean commands, no surrogate bit values."""
    buf=[]
    count=torch.zeros_like(raw[:,:,0],dtype=torch.int)
    prev=torch.zeros_like(raw[:,:,0])
    mins=torch.tensor([p.min_on for p in g.plants]).expand_as(count)
    for k in range(raw.shape[-1]):
        on=(count>0)|(raw[:,:,k]&(prev|(mins<=raw.shape[-1]-k)))
        started=on&~prev
        count=torch.where(started,mins,count)-1
        count=count.clamp(min=0)
        buf.append(on)
        prev=on
    return torch.stack(buf,dim=-1)


def pack(xx):
    return tuple(torch.tensor(np.stack(arr),dtype=torch.float32)
                 for arr in ([x.demand for x in xx],[x.renewable for x in xx],[x.start_soc for x in xx]))


def center(lo,hi,n,c):
    mid=torch.minimum(hi,torch.maximum(lo,n))
    z=2*c-1
    return mid+z*torch.where(z<0,mid-lo,hi-mid)


def score(g,profile,raw,controls):
    d,re,s0=profile
    t=d.shape[-1]
    ctl=controls.clamp(0,1)
    a=[ctl[:,s] for s in slices(g,t)]
    dims=(len(g.plants),g.zones,g.zones,g.zones,len(g.lines),len(g.plants),len(g.lines))
    th,renew,sto,dr,line,res,wires=(c.reshape(len(c),n,t) for n,c in zip(dims,a,strict=True))
    bits=hard_commit(g,raw.reshape(len(raw),len(g.plants),t))
    s=s0
    debt=torch.zeros_like(s0)
    cs=[]; ds=[]; df=[]; rc=[]
    for h in range(t):
        left=t-h-1
        lo=torch.maximum((s-g.battery_power/g.eta).clamp(min=0),s0-left*g.eta*g.battery_power)
        hi=torch.minimum((s+g.eta*g.battery_power).clamp(max=g.battery_energy),
                         s0+left*g.battery_power/g.eta)
        sn=center(lo,hi,s,sto[:,:,h]) if left else s0
        lo=(debt-g.dr_recovery).clamp(min=0)
        hi=(debt+(.30*d[:,:,h]).clamp(max=g.dr_cap)).clamp(max=min(g.dr_backlog,left*g.dr_recovery))
        dn=center(lo,hi,debt,dr[:,:,h]) if left else 0.*debt
        cs.append((sn-s).clamp(min=0)/g.eta)
        ds.append((s-sn).clamp(min=0)*g.eta)
        df.append((dn-debt).clamp(min=0))
        rc.append((debt-dn).clamp(min=0))
        s,debt=sn,dn
    charge,dis,defr,recover=(torch.stack(seq,dim=-1) for seq in (cs,ds,df,rc))
    u=d.new_tensor([v.up for v in g.plants])
    v=d.new_tensor([v.down for v in g.plants])
    c=d.new_tensor([v.capacity for v in g.plants])
    reach=(c/v).ceil().expand_as(bits[:,:,0])
    envelope=[]
    for k in range(t-1,-1,-1):
        reach=torch.where(bits[:,:,k],reach+1,0.)
        envelope.append(torch.minimum(reach*v,c))
    old=torch.zeros_like(envelope[0])
    out=[]
    for h in range(t):
        lo=(old-v).clamp(min=0)
        hi=torch.minimum(old+u,envelope[-1-h])
        old=lo+th[:,:,h]*(hi-lo).clamp(min=0)
        out.append(old)
    p=torch.stack(out,dim=-1)
    cap=d.new_tensor([l[2] for l in g.lines])
    flow=(2*line-1)*cap[:,None]
    gen=torch.stack([p[:,[i for i,v in enumerate(g.plants) if v.zone==z]].sum(1)
                     for z in range(g.zones)],dim=1)
    needed=list((d-defr+recover+charge-dis-gen).unbind(1))
    avail=(torch.minimum((c[:,None]*bits-p).clamp(min=0),u[:,None]*g.reserve_window))*res
    reserve=[avail[:,[i for i,v in enumerate(g.plants) if v.zone==z]].sum(1)
             for z in range(g.zones)]
    free=list(reserve)
    for j,(i,k,capacity) in enumerate(g.lines):
        needed[i]=needed[i]+flow[:,j]
        needed[k]=needed[k]-flow[:,j]
        room=(capacity-flow[:,j].abs()).clamp(min=0)
        w=2*wires[:,j]-1
        net=w*torch.where(w>=0,torch.minimum(free[i],room),torch.minimum(free[k],room))
        free[i]=free[i]-net.clamp(min=0)
        free[k]=free[k]-(-net).clamp(min=0)
        reserve[i]=reserve[i]-net
        reserve[k]=reserve[k]+net
    req=(d*g.reserve_fraction-torch.stack(reserve,dim=1)).clamp(min=0).sum((1,2))
    need=torch.stack(needed,dim=1)
    balance=need-torch.minimum(re,need.clamp(min=0))*renew
    back=balance.clamp(min=0).sum((1,2))
    spill=(-balance).clamp(min=0).sum((1,2))
    old=torch.cat([torch.zeros_like(bits[:,:,:1]),bits[:,:,:-1]],dim=2)
    ons=bits&~old
    fuels=d.new_tensor([v.fuel for v in g.plants])
    online=d.new_tensor([v.online for v in g.plants])
    startup=d.new_tensor([v.startup for v in g.plants])
    cost=(p*fuels[:,None]+online[:,None]*bits+startup[:,None]*ons).sum((1,2))
    cost=cost+g.dr_price*defr.sum((1,2))+g.backup_price*back+g.spill_price*spill+g.reserve_price*avail.sum((1,2))+g.reserve_shortfall_price*req
    return torch.stack([cost,req,back],dim=1)


def replay(g,xs,aa,bb):
    out=[]
    on=[]
    for x,b,a in zip(xs,aa,bb,strict=True):
        q=decode(g,x,b.numpy().astype(int),a.numpy().astype(float))
        if not validate(g,x,q):
            raise RuntimeError("Independent physical constraints failed")
        out.append(physical(g,q))
        on.append(q.on[1::2])
    return np.asarray(out),np.asarray(on)


def mean_score(g,P,F,net):
    with torch.no_grad():
        bb,aa=net(F)
        return score(g,P,bb>=0,aa).mean(0).numpy()


def train(net,g,P,ft,epochs,seed,lr,multiplier):
    rng=torch.Generator().manual_seed(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.002)
    weights=ft.new_tensor([1.,multiplier[0],multiplier[1]])/1000.
    pos_arr=[i*P[0].shape[-1]+j for i in range(1,len(g.plants),2) for j in range(P[0].shape[-1])]
    pos_arr=torch.tensor(pos_arr)
    for e in range(epochs):
        for ix in torch.randperm(len(ft),generator=rng).split(64):
            p=tuple(v[ix] for v in P)
            b,a=net(ft[ix])
            w=b>=0
            c=score(g,p,w,a)
            # Counterfactual feedback from one hard bit per profile; the
            # competing hard action uses the same continuous outputs.
            ind=pos_arr[torch.randint(len(pos_arr),(len(ix),),generator=rng)]
            line=torch.arange(len(ix))
            switch=w.clone()
            switch[line,ind]=~switch[line,ind]
            with torch.no_grad():
                d=(score(g,p,switch,a.detach())-c.detach())@weights
                # Efficient absence of a bit update if no meaningful effect.
                label=torch.where(d<-.03,switch[line,ind],w[line,ind]).float()
                strength=d.abs().clamp(max=1.)*(d.abs()>.03)
            ct=((c@weights).mean()
                +.03*(a-a.detach().clamp(0.,1.)).square().mean()
                +.8*(nn.functional.binary_cross_entropy_with_logits(b[line,ind],label,reduction="none")*strength).mean())
            opt.zero_grad()
            ct.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()


def run(seed,prior,out,nval,ntest,epochs):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    g=case()
    cfg=json.loads((prior/"summary.json").read_text())
    tr,va,te=np.random.SeedSequence(seed).spawn(3)
    dev=scenarios(2,8,cfg["ntrain"],tr,"train")
    val=scenarios(2,8,nval,va,"val")
    test=scenarios(2,8,ntest,te,"test")
    ck=torch.load(prior/"model.pt",weights_only=False) # own checkpoint
    mu,sd=ck["mu"],ck["sd"]
    stan=lambda xs:torch.from_numpy((features(xs)-mu)/sd)
    tx,vx,ex=map(stan,(dev,val,test))
    tp,vp,ep=map(pack,(dev,val,test))
    nb,nc=widths(g,val[0])
    net0=Network(tx.shape[1],nb,nc)
    net0.load_state_dict(ck["models"]["distill"])
    net1=deepcopy(net0)
    net1.load_state_dict(ck["models"]["refined"])
    anchors={"distill":net0,"target_refined":net1}
    choices=[]
    rule_v=np.mean([teacher(g,x)[1] for x in val],0)
    def candidate(p,name):
        val_score=mean_score(g,vp,vx,p)
        choices.append((float(np.maximum(0,val_score[1:]-rule_v[1:]-1e-2)@[160.,320.]),
                        val_score[0],name,deepcopy(p),val_score))
    for k,v in anchors.items():
        candidate(v,k)
    for i,extra in enumerate(((60.,80.),(180.,420.))):
        net=deepcopy(net1)
        for t in (epochs//3,epochs//3,epochs-2*(epochs//3)):
            train(net,g,tp,tx,t,seed+i*3+len(choices),.00022,extra)
            candidate(net,f"outcome_{i}_{len(choices)}")
    choices.sort(key=lambda c:(c[0]>0,c[0] if c[0]>0 else c[1],c[1]))
    winner=next(x for x in choices if x[2].startswith("outcome"))
    named={**anchors,"outcome":winner[3]}
    side={}
    for name,p in named.items():
        with torch.no_grad():
            b,a=p(ex)
            truth,on=replay(g,test,b>=0,a)
            approx=score(g,ep,b>=0,a).numpy()
            np.testing.assert_allclose(approx,truth,atol=.035,rtol=1.e-6)
        side[name]=(truth,on)
    base=np.array([teacher(g,x)[1] for x in test])
    before=side["target_refined"][1]
    result=dict(seed=seed,n=len(test),selected=winner[2],val=winner[-1].tolist(),
                means={"rule":base.mean(0).tolist(),**{k:s[0].mean(0).tolist() for k,s in side.items()}},
                changed_peaker_days=int(np.any(before!=side["outcome"][1],axis=(1,2)).sum()),
                peaker_range=[int(side["outcome"][1].sum((1,2)).min()),int(side["outcome"][1].sum((1,2)).max())],
                checked=len(test),truth={k:s[0].tolist() for k,s in side.items()},
                teacher=base.tolist())
    torch.save(dict(mu=mu,sd=sd,models={k:v.state_dict() for k,v in named.items()}),out/"model.pt")
    (out/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ("truth","teacher")}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--val",type=int,default=64)
    p.add_argument("--test",type=int,default=96)
    p.add_argument("--epochs",type=int,default=24)
    a=p.parse_args()
    run(a.seed,a.prior,a.out,a.val,a.test,a.epochs)

