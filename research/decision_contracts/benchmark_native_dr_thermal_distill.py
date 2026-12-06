"""Distill explicit DR correction atoms, then decode only selected proposals."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from torch import nn
from .benchmark_native_dr_thermal import (
    p,source,storage,metrics,down_room,room_path,send_path,build_uc_model,
    T,U,V,DS,DX,DB,DA,SL,O,WI,WW,SO,SW,DM,DR,TF,
)
from .benchmark_native_dr_thermal_screened import move_screened
from .benchmark_native_dr_thermal_teacher import teach

@njit(cache=True)
def cap(q,f,b,st,dyn,par,bc,prices,rr,active,k,t,di,late,si,w,bb):
    dest=rr[di];src=rr[si]
    j=int(dest[0,0]);s=int(src[0,0])
    if q[DX,j,t]>1.e-9 or q[DA,j,late]>.5:return 0.
    if q[DA,j,t]<.5 and active[j]>=st[j,DM]-1.e-9:return 0.
    lim=dyn[j,t,5];ramp=st[j,DR]
    if t>0:lim=min(lim,q[DS,j,t-1]+ramp)
    lim=min(lim,q[DS,j,t+1]+ramp)
    return min(lim-q[DS,j,t], down_room(q,st,k,t,t+1), room_path(f,dest,t),
               dyn[j,late,5]*par[11]-q[DX,j,late],q[w,s,late],
               room_path(f,src,late),bc[j,t,bb]-b[j,t,bb])

@njit(cache=True)
def atoms(q,f,b,st,dyn,par,bc,prices,rr,ix):
    active=q[DA].sum(axis=1)
    n=0;limit=2048
    ids=np.empty((limit,7),np.int32)
    feat=np.empty((limit,14),np.float32)
    for t in range(q.shape[2]-1):
        for k in range(len(st)):
            thermal=down_room(q,st,k,t,t+1)
            if thermal<.05:continue
            for di in ix[k]:
                if di<0:break
                dest=rr[di];j=int(dest[0,0])
                if q[DX,j,t]>1.e-9:continue
                if q[DA,j,t]<.5 and active[j]>=st[j,DM]-1.e-9:continue
                if dyn[j,t,5]-q[DS,j,t]<.05 or room_path(f,dest,t)<.05:continue
                for late in range(t+1,q.shape[2]):
                    if q[DA,j,late]>.5 or dyn[j,late,5]*par[11]-q[DX,j,late]<.05:continue
                    for si in ix[j]:
                        if si<0:break
                        src=rr[si];s=int(src[0,0])
                        for w in (O,WW,SW):
                            if q[w,s,late]<.05:continue
                            gain=st[k,TF]+(par[6] if w==O else par[4])
                            for bb in range(len(prices)):
                                if gain<=prices[bb]:continue
                                x=cap(q,f,b,st,dyn,par,bc,prices,rr,active,k,t,di,late,si,w,bb)
                                # .05 covers moves after another atom activates this period.
                                if x<.05:continue
                                if n==limit:
                                    limit*=2
                                    i2=np.empty((limit,7),np.int32);i2[:n]=ids;ids=i2
                                    f2=np.empty((limit,14),np.float32);f2[:n]=feat;feat=f2
                                ids[n,0]=k;ids[n,1]=t;ids[n,2]=di;ids[n,3]=late
                                ids[n,4]=si;ids[n,5]=w;ids[n,6]=bb
                                feat[n,0]=np.log1p(x)
                                feat[n,1]=np.log1p(gain-prices[bb])
                                feat[n,2]=np.log1p(thermal)
                                feat[n,3]=np.log1p(q[w,s,late])
                                feat[n,4]=np.log1p(dyn[j,t,5])
                                feat[n,5]=np.log1p(dyn[j,late,5]*par[11])
                                feat[n,6]=t/24.;feat[n,7]=(late-t)/24.
                                feat[n,8]=np.count_nonzero(dest[1:,0]>=0)/4.
                                feat[n,9]=np.count_nonzero(src[1:,0]>=0)/4.
                                feat[n,10]=q[DA,j,t]
                                feat[n,11]=st[j,DM]-active[j]
                                feat[n,12]=1. if w==O else 0.
                                feat[n,13]=bb/max(1,len(prices)-1)
                                n+=1
    return ids[:n].copy(),feat[:n].copy()

@njit(cache=True)
def decode(q0,f0,b0,st,dyn,par,bc,prices,rr,ids,requested):
    q,f,b=q0.copy(),f0.copy(),b0.copy()
    active=q[DA].sum(axis=1)
    gain=0.;moves=0
    for i in range(len(ids)):
        k,t,di,late,si,w,bb=ids[i]
        j=int(rr[di,0,0]);s=int(rr[si,0,0])
        x=min(requested[i],cap(q,f,b,st,dyn,par,bc,prices,rr,active,k,t,di,late,si,w,bb))
        margin=st[k,TF]-prices[bb]+(par[6] if w==O else par[4])
        if x<(.05 if q[DA,j,t]>.5 else .1) or margin<=0:continue
        if q[DA,j,t]<.5:q[DA,j,t]=1.;active[j]+=1.
        b[j,t,bb]+=x
        q[DS,j,t]+=x;q[DX,j,late]+=x;q[T,k,t]-=x
        q[w,s,late]-=x
        if w==WW:q[WI,s,late]+=x
        if w==SW:q[SO,s,late]+=x
        for h in range(t,late):q[DB,j,h]+=par[0]*x
        send_path(f,rr[di],t,x);send_path(f,rr[si],late,x)
        gain+=par[0]*x*margin;moves+=1
    return q,f,b,gain,moves

def get(c,b,rr):
    return b[2],b[4],b[3],c.st,c.dyn,c.costs,c.block,c.dr_cost,rr

def plan(base,q,f,b,gu):
    assert np.array_equal(q[[SL,U,V]],base[2][[SL,U,V]])
    assert np.array_equal(q[DB,:,-1],base[2][DB,:,-1])
    return (base[0]-gu,base[1],q,b,f,base[5])

def training_rows(args,ix):
    q,f,b,g,shift,n,trace=teach(*args,ix,True)
    at,x=atoms(*args,ix)
    am={tuple(row[:7].astype(int)):row[7] for row in trace}
    y=np.array([am.get(tuple(row),0.) for row in at],np.float32)
    missed=sum(am.values())-float(y.sum(dtype=np.float64))
    replica=decode(*args,trace[:,:7].astype(np.int32),trace[:,7])
    original=move_screened(*args,ix,True)
    assert n==len(trace)==replica[4]==original[5]
    assert all(np.array_equal(a,b) for a,b in zip((q,f,b,g),original[:4]))
    assert all(np.allclose(a,b,rtol=0,atol=1.e-8) for a,b in zip((q,f,b,g),replica[:4]))
    # Keep every positive and a reproducible 1:6 sample of negative atoms.
    rng=np.random.default_rng(413)
    pos=np.flatnonzero(y>0);neg=np.flatnonzero(y==0)
    sel=np.concatenate((pos,rng.choice(neg,min(len(neg),max(64,len(pos)*6)),replace=False)))
    return x[sel],y[sel],float(missed),float(shift),n

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",required=True,type=Path)
    opt=a.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(43189);torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads((p.ROOT/"native_ramp_v1/cohort.json").read_bytes())
    assert not {r["scenario_id"] for r in pool["dev"]}&{r["scenario_id"] for r in pool["test"]}
    allx=[];ally=[];missed=shift=0.
    for i,r in enumerate(pool["dev"]):
        dst=opt.out/(r["scenario_id"]+".npz")
        if not dst.exists():
            _,c,b,rr,ix=source(net,recipes,r);base,_=storage(c,b,rr,ix)
            x,y,m,s,n=training_rows(get(c,base,rr),ix)
            tmp=dst.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,x=x,y=y,missed=m,shift=s,n=n);tmp.replace(dst)
        with np.load(dst) as z:
            allx.append(z["x"]);ally.append(z["y"]);missed+=float(z["missed"]);shift+=float(z["shift"])
            print("train",i+1,len(z["y"]),int(np.sum(z["y"]>0)),int(z["n"]),flush=True)
    X=torch.from_numpy(np.concatenate(allx));Y=torch.from_numpy(np.concatenate(ally))
    assert bool((Y>0).any())
    mu=X.mean(0);sd=X.std(0).clamp(min=.1);XX=(X-mu)/sd
    mod=nn.Sequential(nn.Linear(14,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))
    optm=torch.optim.AdamW(mod.parameters(),lr=.004)
    for _ in range(35):
        for j in torch.randperm(len(Y)).split(512):
            z=mod(XX[j]);yy=Y[j];pos=yy>0
            loss=nn.functional.binary_cross_entropy_with_logits(z[:,0],pos.float())
            if pos.any():loss=loss+nn.functional.smooth_l1_loss(z[pos,1],torch.log1p(yy[pos]))
            optm.zero_grad();loss.backward();optm.step()
    mod.eval()
    torch.save(dict(state=mod.state_dict(),mean=mu,std=sd),opt.out/"model.pt")
    rows=[]
    for i,r in enumerate(pool["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():rows.append(json.loads(dst.read_bytes()));continue
        d,c,b,rr,ix=source(net,recipes,r);base,_=storage(c,b,rr,ix);args=get(c,base,rr)
        milp_model=build_uc_model(d)
        arms={}
        for name in (("fixed","learn","teacher") if i%2==0 else ("teacher","learn","fixed")):
            times=[]
            for j in range(3):
                ta=perf_counter();count=None;used=None
                if name=="teacher":q,f,b,g,_,moves=move_screened(*args,ix,True)
                else:
                    at,x=atoms(*args,ix);count=len(at)
                    cap0=np.expm1(x[:,0].astype(np.float64))
                    margin=np.expm1(x[:,1].astype(np.float64))
                    if name=="learn":
                        with torch.no_grad():zz=mod((torch.from_numpy(x)-mu)/sd)
                        qty=np.minimum(cap0,np.expm1(np.maximum(zz[:,1].numpy(),0.)))
                        score=qty*margin*torch.sigmoid(zz[:,0]).numpy()
                    else:score=cap0*margin;qty=np.full(len(x),1.e12)
                    sel=np.argsort(-score,kind="stable")[:128]
                    sel=sel[np.argsort(at[sel,1],kind="stable")]
                    used=len(sel);q,f,b,g,moves=decode(*args,at[sel],qty[sel])
                times.append(perf_counter()-ta)
            pp=plan(base,q,f,b,g)
            arms[name]=dict(metrics(c,pp,float(np.median(times[1:]))),moves=moves,proposals=used,candidates=count,audit=p.audit_physical(d,pp,model=milp_model))
        out=dict(r,base=metrics(c,base,0),**arms)
        temp=dst.with_suffix(".tmp");temp.write_text(json.dumps(out));temp.replace(dst)
        rows.append(out)
        print("test",i+1,[(k,round(out[k]["eur"]-out["base"]["eur"]),out[k]["moves"],out[k]["candidates"]) for k in arms],flush=True)
    sm=dict(n=len(rows),train_teacher_amount_not_in_static_candidates=missed,
            train_teacher_shift_mwh=shift,max_audit=max(r[k]["audit"] for r in rows for k in ("teacher","learn","fixed")))
    for u,v in (("learn","fixed"),("learn","teacher"),("fixed","teacher"),("teacher","base")):
        d=sm[u+"_"+v]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r[u][k]-r[v][k] for r in rows])
            d[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),wins=int(np.sum(z< -1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(sm,indent=2));print(json.dumps(sm),flush=True)

if __name__=="__main__":main()
