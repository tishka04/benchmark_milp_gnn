"""Compare shared zone/hour residuals to a parameter-matched dense head."""
import argparse
import json
from pathlib import Path
import numpy as np
from numba import njit
import torch
from torch import nn

from .coupled_v6_compound_teacher import (
    case, events, feat, local_weather, lull, mutate, pack, profiles, roll_grids, teacher,
)
from .coupled_coverage_benchmark import prep, vec, Plan, forward
from .coupled_reserve_decoder import score, deliver
from .coupled_compiled_network import affine_act
from .coupled_ood_compiled_both import block
from .coupled_reference import solve_reference

IDX=np.array([[0,1,4,6,8,11,12],[2,3,5,7,9,13,14]],dtype=np.int64)
NF=27
WIDTH=64


@njit(cache=True)
def local_inputs(d,r,s,u,c,bit,raw):
    t=d.shape[1]
    result=np.empty((2,t,NF))
    avail=np.zeros((2,t))
    up=np.zeros((2,t))
    # Reconstruct the binary latching exactly, without evaluating a dispatch.
    for j in range(4):
        left=0
        was=False
        for h in range(t):
            on=left>0 or (bit[j*t+h]>=0 and (was or t-h>=int(u[j,6])))
            if on and not was:
                left=int(u[j,6])
            left=max(0,left-1)
            was=on
            if on:
                avail[j//2,h]+=u[j,0]
                up[j//2,h]+=min(u[j,0],(h+1)*u[j,1])
    for z in range(2):
        nz=1-z
        for h in range(t):
            row=result[z,h]
            net=(d[z,h]-r[z,h])/70.
            nbr=(d[nz,h]-r[nz,h])/70.
            nxt=min(h+1,t-1)
            prev=max(0,h-1)
            peak=-1.e6
            mean=0.
            for k in range(h,t):
                pressure=(d[z,k]*(1.+c[10])-r[z,k]-up[z,k])/40.
                peak=max(peak,pressure)
                mean+=pressure
            row[0]=d[z,h]/70.; row[1]=r[z,h]/25.
            row[2]=net; row[3]=nbr
            row[4]=(d[z,nxt]-r[z,nxt])/70.-net
            row[5]=net-(d[z,prev]-r[z,prev])/70.
            row[6]=peak; row[7]=mean/(t-h)
            row[8]=(up[z,h]-d[z,h]+r[z,h])/40.
            row[9]=(up[nz,h]-d[nz,h]+r[nz,h])/40.
            row[10]=s[z]/30.; row[11]=s[nz]/30.
            row[12]=h/max(1,t-1)
            row[13]=c[0]/40.; row[14]=c[2]/20.; row[15]=c[4]/15.
            sign=1. if z==0 else -1.
            row[16]=sign*(raw[10*t+h]-.5)
            row[17]=sign*(raw[15*t+h]-.5)
            row[18]=d[z,h]*c[10]/15.
            row[19]=avail[z,h]/100.
            for k in range(7):
                row[20+k]=raw[IDX[z,k]*t+h]-.5
    return result


@njit(cache=True)
def join_delta(v):
    t=v.shape[1]
    q=np.zeros((16,t))
    for z in range(2):
        for k in range(7):
            q[IDX[z,k]]=v[z,:,k]
    q[10]=.5*(v[0,:,7]-v[1,:,7])
    q[15]=.5*(v[0,:,8]-v[1,:,8])
    return q.ravel()


@njit(cache=True)
def residual(x,w,shared):
    if shared:
        z=np.empty((2,x.shape[1],9))
        for i in range(2):
            for h in range(x.shape[1]):
                z[i,h]=w[2]@affine_act(w[0],w[1],x[i,h])+w[3]
        delta=join_delta(z)
    else:
        delta=w[2]@affine_act(w[0],w[1],x.flatten())+w[3]
    return .35*np.tanh(delta)


@njit(cache=True)
def corrected_forward(d,r,s,u,c,base,mu,sd,av,w,shared):
    f=(np.concatenate((d.ravel(),r.ravel(),(d-r).ravel(),s,av))-mu)/sd
    h=affine_act(base[0],base[1],f)
    h=affine_act(base[2],base[3],h)
    bit=base[4]@h+base[5]
    raw=base[6]@h+base[7]+.5
    x=local_inputs(d,r,s,u,c,bit,raw)
    return deliver(d,r,s,u,c,bit,raw+residual(x,w,shared),True)


class Head(nn.Module):
    def __init__(self, shared):
        super().__init__()
        self.shared=shared
        dims=(NF,WIDTH,9) if shared else (16*NF,4,128)
        self.net=nn.Sequential(nn.Linear(*dims[:2]),nn.GELU(),nn.Linear(*dims[1:]))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        if not self.shared:
            return .35*self.net(x.flatten(1)).tanh()
        y=self.net(x)
        t=x.shape[2]
        q=x.new_zeros((len(x),16,t))
        for z in range(2):
            q[:,IDX[z],:]=y[:,z,:,:7].transpose(1,2)
        q[:,10]=.5*(y[:,0,:,7]-y[:,1,:,7])
        q[:,15]=.5*(y[:,0,:,8]-y[:,1,:,8])
        return .35*q.flatten(1).tanh()


def encode(g,xs,ck):
    state=ck["models"]["floor"]
    X=feat(g,xs,ck)
    with torch.no_grad():
        h=X
        for layer in ("core.0","core.2"):
            h=nn.functional.gelu(nn.functional.linear(h,state[layer+".weight"],state[layer+".bias"]))
        logit=nn.functional.linear(h,state["b.weight"],state["b.bias"])
        raw=nn.functional.linear(h,state["c.weight"],state["c.bias"])+.5
    (u,c),_,_,_=prep(g,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":state}))
    F=torch.as_tensor(np.asarray([local_inputs(x.demand,x.renewable,x.start_soc,u,c,b,a)
                                  for x,b,a in zip(xs,logit.numpy(),raw.numpy(),strict=True)]),dtype=torch.float32)
    return F,logit>=0,raw


def fit(model,groups,seed,epochs):
    opt=torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.002)
    rng=torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for j in torch.randperm(len(groups),generator=rng).tolist():
            g,q,F,bit,a,v,target,stress=groups[j]
            for i in torch.randperm(len(a),generator=rng).split(64):
                delta=model(F[i])
                val,_,_,trace=score(g,tuple(p[i] for p in q),bit[i],a[i]+delta,True,trace=True)
                price=(val[:,0]-v[i,0])/1000.
                reserve=val[:,1]-v[i,1]
                backup=val[:,2]-v[i,2]
                # Both heads see identical physical targets and objectives.
                traj=0.
                for k,scale in (("thermal",20.),("battery",10.),("debt",10.),("flow",15.),("reserve",9.)):
                    traj=traj+((trace[k]-target[k][i])/scale).square().flatten(1).mean(1)
                if stress:
                    loss=1.7*backup+.65*price+2.*price.relu()+3.8*reserve.relu()+.15*reserve+9.*traj
                else:
                    loss=2.*(price.relu()+reserve.relu()+backup.relu())+14.*traj+50.*delta.square().mean(1)
                opt.zero_grad()
                loss.mean().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
                opt.step()


def train(root,out,seed,ckid,ntrain,epochs):
    torch.manual_seed(seed)
    ck=torch.load(root/f"v6_floor_guard_{ckid}.pt",weights_only=False)
    g=case(); groups=[]; opp=[]
    physical=np.random.default_rng(seed+127)
    for j in range(12):
        sf=physical.uniform(.85,1.14,(5,4))
        sf[:4,0]=physical.uniform(.77,.98,4)
        sf[:4,1]=physical.uniform(.47,.81,4)
        sf[:4,2]=physical.uniform(.58,.93,4)
        sf[4]=[physical.uniform(.41,.78),physical.uniform(1.40,2.2),1.,1.]
        gg=g if j<2 else mutate(g,sf)
        if j<3:
            xs=profiles(seed+j,ntrain,"normal")
        elif j%2:
            xs=tuple(local_weather(seed+j,ntrain,j>=6))
        else:
            xs=tuple(events(seed+j,ntrain,"compound" if j>=6 else "front"))
        F,bit,a=encode(gg,xs,ck)
        q=pack(xs); v=score(gg,q,bit,a,True)
        if j>=6:
            tgt,gain=teacher(gg,q,bit,a,v,steps=28)
            opp.append([int((gain>.02).sum()),float(gain.mean())])
            print("teacher",j,opp[-1],flush=True)
        else:
            tgt=a
        target=score(gg,q,bit,tgt,True,trace=True)[-1]
        groups.append((gg,q,F,bit,a,v,target,j>=6))
    states={}
    for name in ("shared","dense"):
        torch.manual_seed(seed+7)
        m=Head(name=="shared")
        fit(m,groups,seed+20,epochs)
        states[name]=m.state_dict()
        print("trained",name,sum(q.numel() for q in m.parameters()),flush=True)
    ck={**ck,"heads":states,"opportunities":opp}
    torch.save(ck,out.with_suffix(".pt"))
    return ck


def evaluate(ck,out,seed,n,reverse,cases=None):
    g=case(); grids=roll_grids(g)
    result={}
    if cases is None:
        cases=[("compound",grids[int(reverse)],tuple(lull(seed+19813,n,True))),
                      ("severe",grids[int(not reverse)],tuple(lull(seed+49693,n,False))),
               ("normal",g,profiles(seed+39731,n,"normal"))]
    for tag,gg,xs in cases:
        cmds={}
        for name in ("replay","floor",*ck["heads"]):
            state=ck["models"][name if name in ("replay","floor") else "floor"]
            (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":state}))
            av=vec(gg).astype(float)
            if name in ("replay","floor"):
                cmds[name]=lambda x,u=u,c=c,w=w,mu=mu,sd=sd,av=av:Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))
            else:
                h=ck["heads"][name]
                wh=tuple(np.ascontiguousarray(h[k].numpy(),np.float64) for k in
                         ("net.0.weight","net.0.bias","net.2.weight","net.2.bias"))
                cmds[name]=lambda x,u=u,c=c,w=w,mu=mu,sd=sd,av=av,wh=wh,sh=ck.get("head_sharing",{}).get(name,name=="shared"):Plan(
                    *corrected_forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,wh,sh))
        data=block(gg,xs,cmds,4,seed)
        assert all(np.array_equal(cmds["floor"](x).on,cmds[name](x).on) for name in cmds for x in xs)
        refs=[solve_reference(gg,x,mip_rel_gap=1e-8,time_limit=3.) for x in xs]
        assert all(r.plan is not None and r.lower>0 for r in refs)
        z=np.array([[r.upper,r.lower,r.plan.reserve_shortfall.sum(),r.plan.backup.sum()] for r in refs])
        data["ref"]=z.tolist()
        vals={name:np.asarray([r["values"][name] for r in data["days"]]) for name in cmds}
        idx=np.random.default_rng(seed+63).integers(0,n,(5000,n))
        data["readout"]={}
        def compare(a,b):
            diff=a-b
            return dict(mean=diff.mean(0).tolist(),ci=np.quantile(diff[idx].mean(1),[.025,.975],axis=0).T.tolist())
        for name,a in vals.items():
            gap=100.*(a[:,0,None]/z[:,:2]-1.)
            tm=np.asarray([np.median([rep[name][0] for rep in row["times"]]) for row in data["days"]])
            data["readout"][name]=dict(median=np.median(gap,axis=0).tolist(),vs_floor=compare(a,vals["floor"]),
                vs_replay=compare(a,vals["replay"]),vs_control=compare(a,vals[ck.get("head_control","dense")]),
                ms=[float(np.median(tm)),float(np.quantile(tm,.95))],
                gap_ci=np.quantile(np.median(gap[idx],axis=1),[.025,.975],axis=0).T.tolist(),
                vs_milp=compare(a,np.delete(z,1,axis=1)))
        result[tag]=data
        print(tag,json.dumps(data["readout"]),flush=True)
        out.write_text(json.dumps(dict(seed=seed,n=n,opportunities=ck["opportunities"],test=result),indent=2),encoding="utf-8")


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


