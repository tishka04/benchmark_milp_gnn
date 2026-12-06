"""Redispatch inside the native feasible set, then learn the order of sweeps.

No Pyomo/HiGHS in candidate generation, scoring, training, or inference.
Candidate actions conserve nodal balances exactly along 0/1/2-edge paths.
"""
import argparse,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch
from torch import nn
from .benchmark_native_decoder import (T,U,V,N,SO,SW,WI,WW,O,SL,TC,TM,TR,TS,TD,TP,TU,TF,NC,NM,NK,pack)
from .benchmark_native_service import run_rank,audit_physical,safe
from .benchmark_native_thermal_trim import trim
from .benchmark_native_train import split
from src.milp.scenario_loader import load_scenario_data

NREC=12

def paths(c):
    adjacent=[[] for _ in range(len(c.st))]
    for j,k,l,sg,cp in c.topology:
        j,k,l=int(j),int(k),int(l)
        if l>=0:
            adjacent[j].append((k,l,int(sg),cp))
            adjacent[k].append((j,l,-int(sg),cp))
    rec=[]
    for j,neigh in enumerate(adjacent):
        rec.append((j,j,-1,0,0,-1,0,0))
        for k,l,s,cap in neigh:
            rec.append((j,k,l,s,cap,-1,0,0))
            for z,l2,s2,cap2 in adjacent[k]:
                if z!=j:rec.append((j,z,l,s,cap,l2,s2,cap2))
    return np.asarray(rec,dtype=float)

@njit
def tb(q,st,j,t):
    a=st[j]; u=q[U,j,t]; v=q[V,j,t]
    pp=a[TP] if t==0 else q[T,j,t-1]
    pu=a[TU] if t==0 else q[U,j,t-1]
    w=pu-u+v
    lo=max(a[TM]*u,pp-a[TR]*u-a[TD]*w)
    hi=min(a[TC]*u,pp+a[TR]*pu+a[TS]*v)
    if t+1<q.shape[2]:
        nu=q[U,j,t+1]; nv=q[V,j,t+1]; npow=q[T,j,t+1]
        nw=u-nu+nv
        lo=max(lo,npow-a[TR]*u-a[TS]*nv)
        hi=min(hi,npow+a[TR]*nu+a[TD]*nw)
    return lo,hi

@njit
def nb(q,st,j,t):
    a=st[j]; lo=a[NM]; hi=a[NC]; ramp=.5*hi
    if t>0:lo=max(lo,q[N,j,t-1]-ramp);hi=min(hi,q[N,j,t-1]+ramp)
    if t+1<q.shape[2]:lo=max(lo,q[N,j,t+1]-ramp);hi=min(hi,q[N,j,t+1]+ramp)
    return lo,hi

@njit
def sweep(q0,flow0,st,route,params,recipe):
    q=q0.copy();flow=flow0.copy(); saved=0.; cross=0.; ops=0
    nt=q.shape[2]
    # Orders differ in trading off current marginal savings vs scarce volume, and time direction.
    priority=recipe%4
    chronology=recipe//4
    for p in range(2):
        rev=(chronology==1 or (chronology==2 and p==1))
        for step in range(nt):
            t=nt-1-step if rev else step
            for _ in range(80):
                best=0.; amount=0.; rate=0.; ix=-1; chosen_src=-1; chosen_sink=-1
                for i in range(len(route)):
                    j,k,l,sg,cap,m,sg2,cap2=route[i]
                    j,k,l,m=int(j),int(k),int(l),int(m)
                    room=1.e12
                    if l>=0:room=min(room,cap-sg*flow[l,t])
                    if m>=0:room=min(room,cap2-sg2*flow[m,t])
                    if room<.05:continue
                    jtlo,jthi=tb(q,st,j,t); jnlo,jnhi=nb(q,st,j,t)
                    ktlo,kthi=tb(q,st,k,t); knlo,knhi=nb(q,st,k,t)
                    # Sources: unused surplus, wind/solar revival, cheap thermal/nuclear.
                    savail=(q[O,j,t],q[WW,j,t],q[SW,j,t],jthi-q[T,j,t],jnhi-q[N,j,t])
                    scost=(-params[6],-params[4],-params[4],st[j,TF],st[j,NK])
                    # Sinks: replace thermal/nuclear generation or reduce involuntary slack.
                    kavail=(q[T,k,t]-ktlo,q[N,k,t]-knlo,q[SL,k,t])
                    kcost=(st[k,TF],st[k,NK],params[3])
                    for u in range(5):
                        if savail[u]<.05:continue
                        for v in range(3):
                            if j==k and ((u==3 and v==0) or (u==4 and v==1)): continue
                            dq=min(room,savail[u],kavail[v]); gain=kcost[v]-scost[u]
                            if dq<.05 or gain<=1.e-6:continue
                            merit=gain*dq
                            if priority==1:merit=gain*np.sqrt(dq)
                            if priority==2:merit=gain*(dq**.20)
                            if priority==3:merit=gain*dq*(1.15 if v==2 else 1.)*(1.12 if l<0 else 1.)
                            if merit>best:
                                best=merit;amount=dq;rate=gain;ix=i;chosen_src=u;chosen_sink=v
                if ix<0:break
                j,k,l,sg,cap,m,sg2,cap2=route[ix]
                j,k,l,m=int(j),int(k),int(l),int(m)
                if chosen_src==0:q[O,j,t]-=amount
                elif chosen_src==1:q[WW,j,t]-=amount;q[WI,j,t]+=amount
                elif chosen_src==2:q[SW,j,t]-=amount;q[SO,j,t]+=amount
                elif chosen_src==3:q[T,j,t]+=amount
                else:q[N,j,t]+=amount
                if chosen_sink==0:q[T,k,t]-=amount
                elif chosen_sink==1:q[N,k,t]-=amount
                else:q[SL,k,t]-=amount
                if l>=0:flow[l,t]+=sg*amount;cross+=amount
                if m>=0:flow[m,t]+=sg2*amount
                saved+=rate*amount;ops+=1
    return q,flow,saved,cross,ops

def apply(c,base,route,recipe):
    q,f,save,cross,ops=sweep(base[2],base[4],c.st,route,c.costs,recipe)
    out=(base[0]-save,q[SL].sum()*c.costs[0],q,base[3],f,base[5])
    assert np.array_equal(q[U],base[2][U]) and np.all(q[SL]<=base[2][SL]+1.e-7)
    return out,dict(cross=float(cross*c.costs[0]),moves=int(ops))

def features(c,q):
    f=q[2]
    features=[]
    for v in [f[T],f[U]*1000.,f[SL],f[O],f[WW]+f[SW],f[N],c.dyn[:,:,0],c.st[:,TF],
              c.st[:,NK],np.abs(q[4]),c.topology[:,4],
              f[T]-f[U]*c.st[:,TM,None],c.st[:,NC,None]-f[N]]:
        features.extend(np.log1p(np.maximum(0.,np.asarray([np.mean(v),np.std(v),np.max(v)]))/100.))
    features.extend([len(c.st)/150.,c.costs[1]/1000.,c.costs[6]/1000.,c.costs[3]/10000.])
    return np.asarray(features,dtype=np.float32)

def anchor(model,p):
    d=load_scenario_data(p);c=pack(d)
    q,_,y=run_rank(c,model,"net_point",return_signals=True)
    b,_=trim(c,y,q)
    return d,c,q,b

def train(a,old):
    samples=[]; labels=[]
    rows=[p for g,p in split()["train"] if g=="high"][:32]+[p for g,p in split()["train"] if g=="medium"][:16]
    for i,p in enumerate(rows):
        _,c,_,b=anchor(old,p)
        route=paths(c)
        sample=features(c,b)
        values=[apply(c,b,route,k)[0][0] for k in range(NREC)]
        savings=(b[0]-np.asarray(values))/c.scale
        samples.append(sample); labels.append(savings)
        if (i+1)%12==0:print("arithmetic training scenarios",i+1,flush=True)
    x=torch.from_numpy(np.stack(samples)); z=np.stack(labels)
    fixed=list(np.argsort(-z.mean(0))[:2].astype(int).tolist())
    st=np.maximum(z.std(0).mean(),1.e-5)
    y=torch.from_numpy(((z-z.mean(1,keepdims=True))/st).astype(np.float32))
    m=nn.Sequential(nn.Linear(x.shape[1],32),nn.SiLU(),nn.Linear(32,NREC))
    opt=torch.optim.AdamW(m.parameters(),lr=.004)
    for _ in range(160):
        loss=(m(x)-y).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    torch.save(dict(state=m.state_dict(),nfeatures=x.shape[1],fixed=fixed,train_cases=len(rows)),a.out/"coordinate.pt")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    a=parser.parse_args()
    torch.set_num_threads(1);torch.manual_seed(93017)
    oldcfg=torch.load(a.checkpoint,weights_only=True)
    old=nn.Sequential(nn.Linear(oldcfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    old.load_state_dict(oldcfg["state"]);old.eval()
    if not (a.out/"coordinate.pt").exists():train(a,old)
    ck=torch.load(a.out/"coordinate.pt",weights_only=True)
    model=nn.Sequential(nn.Linear(ck["nfeatures"],32),nn.SiLU(),nn.Linear(32,NREC))
    model.load_state_dict(ck["state"]);model.eval()
    rows=[]
    for r in json.loads((a.out/"cohort.json").read_bytes())["test"]:
        d,c,before,b=anchor(old,Path(r["path"]))
        assert d.scenario_id==r["scenario_id"]
        route=paths(c)
        with torch.no_grad():pred=np.argsort(-model(torch.from_numpy(features(c,b))).numpy())[:2].tolist()
        allout=dict(r,ranker_eur=before[0],ranker_ue=before[1],trim_eur=b[0],trim_ue=b[1],nn_recipes=pred,rule_recipes=ck["fixed"])
        for arm,allowed,ids in (("local",False,ck["fixed"]),("fixed",True,ck["fixed"]),("neural",True,pred)):
            tr=route if allowed else route[route[:,2]<0.]
            t=perf_counter(); opts=[apply(c,b,tr,k) for k in ids]
            q,stat=min(opts,key=lambda x:x[0][0])
            assert q[0]<=b[0]+1.e-5 and q[1]<=b[1]+1.e-5
            allout[arm]=dict(eur=q[0],ue=q[1],**stat,seconds=perf_counter()-t,
                             audited_violation=audit_physical(d,q) if arm=="neural" else None)
        rows.append(allout)
        print(r["path"],round(b[0]-allout["neural"]["eur"]),round(allout["fixed"]["eur"]-allout["neural"]["eur"]),flush=True)
    m=lambda x:float(median(x))
    result=dict(n=len(rows),fixed_recipes=ck["fixed"],train_cases=ck["train_cases"],
       trim_gain=m([r["ranker_eur"]-r["trim_eur"] for r in rows]),
       arms={arm:dict(gain=m([r["trim_eur"]-r[arm]["eur"] for r in rows]),
            gain_vs_local=m([r["local"]["eur"]-r[arm]["eur"] for r in rows]),
            wins_vs_local=sum(r[arm]["eur"]<r["local"]["eur"]-1.e-4 for r in rows),
            wins_vs_fixed=sum(r[arm]["eur"]<r["fixed"]["eur"]-1.e-4 for r in rows),
            losses_vs_fixed=sum(r[arm]["eur"]>r["fixed"]["eur"]+1.e-4 for r in rows),
            gain_vs_fixed=m([r["fixed"]["eur"]-r[arm]["eur"] for r in rows]),
            gains_at_trim=sum(r["trim_eur"]-r[arm]["eur"]>1.e-4 for r in rows),
            median_ue_mwh=m([r[arm]["ue"] for r in rows]),median_cross_mwh=m([r[arm]["cross"] for r in rows]),
            median_seconds=m([r[arm]["seconds"] for r in rows])) for arm in ("local","fixed","neural")})
    (a.out/"evaluation.json").write_text(json.dumps(dict(summary=result,rows=rows),indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":main()

