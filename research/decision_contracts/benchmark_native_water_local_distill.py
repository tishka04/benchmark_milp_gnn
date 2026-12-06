"""Re-time already scheduled hydro generation to displace thermal.

Replace hydro's former power output with stranded electricity. Preserve
each reservoir's terminal state, all demand service and commitment.
"""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from torch import nn
from .benchmark_native_dr_thermal_distill import get,plan,move_screened
from .benchmark_native_dr_thermal import (
    p,source,storage,metrics,build_uc_model,down_room,room_path,send_path,
    T,U,V,SL,O,WI,WW,SO,SW,TF,
)
from .benchmark_native_decoder import H,HQ,HE,HC
from .benchmark_native_hydro_retime import move
from . import benchmark_native_coverage_echo as ref

@njit(cache=True)
def trace(q0,f0,st,par,rr,ix,allow_advance):
    q,f=q0.copy(),f0.copy()
    dt=par[0];nt=q.shape[2];n=len(st)
    saved=0.;shifted=0.;count=0
    spill=(O,WW,SW) if par[6]>=par[4] else (WW,SW,O)
    events=[(0.,0.,0.,0.,0.,0.,0.)]
    order=np.argsort(st[:,TF])[::-1]
    for k in order:
        if st[k,TF]<0.:continue
        for to in range(nt):
            if down_room(q,st,k,to,to+1)<.05:continue
            for ri in ix[k]:
                if ri<0:break
                dest=rr[ri];h=int(dest[0,0])
                if st[h,HE]<.05:continue
                room=min(st[h,HC]-q[H,h,to],down_room(q,st,k,to,to+1),room_path(f,dest,to))
                if room<.05:continue
                # Donor candidates ordered by distance then earlier before later.
                for lag in range(1,nt):
                    if room<.05:break
                    for direction in (-1,1):
                        old=to+direction*lag
                        if old<0 or old>=nt or (direction==1 and not allow_advance):continue
                        if q[H,h,old]<.05:continue
                        available=min(q[H,h,old],room)
                        if old<to:
                            for t in range(old,to):
                                available=min(available,(st[h,HE]-q[HQ,h,t])/dt)
                        else:
                            for t in range(to,old):
                                available=min(available,q[HQ,h,t]/dt)
                        if available<.05:continue
                        for sj in ix[h]:
                            if sj<0 or available<.05:break
                            route=rr[sj];s=int(route[0,0])
                            if q[O,s,old]+q[WW,s,old]+q[SW,s,old]<.05:continue
                            for w in spill:
                                margin=st[k,TF]+(par[6] if w==O else par[4])
                                if margin<=0:continue
                                x=min(available,q[w,s,old],room_path(f,route,old))
                                if x<.05:continue
                                q[H,h,old]-=x;q[H,h,to]+=x;q[T,k,to]-=x
                                q[w,s,old]-=x
                                if w==WW:q[WI,s,old]+=x
                                if w==SW:q[SO,s,old]+=x
                                if old<to:
                                    for t in range(min(old,to),max(old,to)):q[HQ,h,t]+=dt*x if old<to else -dt*x
                                else:
                                    for t in range(to,old):q[HQ,h,t]-=dt*x
                                send_path(f,route,old,x);send_path(f,dest,to,x)
                                events.append((float(k),float(to),float(ri),float(old),float(sj),float(w),x))
                                saved+=dt*x*margin;shifted+=dt*x;count+=1
                                available-=x;room-=x
    ret=np.empty((count,7))
    for i in range(count):
        for j in range(7):ret[i,j]=events[i+1][j]
    return q,f,saved,shifted,count,ret

@njit(cache=True)
def interval(q,st,h,old,to,dt):
    room=1.e12
    for t in range(min(old,to),max(old,to)):
        room=min(room,((st[h,HE]-q[HQ,h,t]) if old<to else q[HQ,h,t])/dt)
    return room

@njit(cache=True)
def make_atoms(q,f,st,par,rr,ix):
    n,nt=q[T].shape
    capn=1024
    ids=np.empty((capn,6),np.int32)
    feature=np.empty((capn,12),np.float32)
    pos=0
    for k in range(n):
        if st[k,TF]<0:continue
        for to in range(nt):
            head=down_room(q,st,k,to,to+1)
            if head<.05:continue
            for ri in ix[k]:
                if ri<0:break
                dest=rr[ri];h=int(dest[0,0])
                if st[h,HE]<.05:continue
                dst=room_path(f,dest,to)
                room=min(st[h,HC]-q[H,h,to],head,dst)
                if room<.05:continue
                for old in range(nt):
                    if old==to:continue
                    if q[H,h,old]<.05:continue
                    ww=interval(q,st,h,old,to,par[0])
                    lim=min(room,q[H,h,old],ww)
                    if lim<.05:continue
                    for sj in ix[h]:
                        if sj<0:break
                        src=rr[sj];s=int(src[0,0])
                        if max(q[O,s,old],q[SW,s,old],q[WW,s,old])<.05:continue
                        wire=room_path(f,src,old)
                        if wire<.05:continue
                        for w in (O,WW,SW):
                            x=min(lim,wire,q[w,s,old])
                            gain=st[k,TF]+(par[6] if w==O else par[4])
                            if x<.05 or gain<=0:continue
                            if pos==capn:
                                capn*=2
                                nxt=np.empty((capn,6),np.int32);nxt[:pos]=ids;ids=nxt
                                ff=np.empty((capn,12),np.float32);ff[:pos]=feature;feature=ff
                            ids[pos,0]=k;ids[pos,1]=to;ids[pos,2]=ri;ids[pos,3]=old;ids[pos,4]=sj;ids[pos,5]=w
                            feature[pos,0]=np.log1p(x);feature[pos,1]=np.log1p(gain)
                            feature[pos,2]=np.log1p(head);feature[pos,3]=np.log1p(q[H,h,old])
                            feature[pos,4]=np.log1p(q[w,s,old]);feature[pos,5]=np.log1p(ww)
                            feature[pos,6]=np.log1p(st[h,HC]-q[H,h,to])
                            feature[pos,7]=to/24.;feature[pos,8]=(to-old)/24.
                            feature[pos,9]=np.count_nonzero(dest[1:,0]>=0)/4.
                            feature[pos,10]=np.count_nonzero(src[1:,0]>=0)/4.
                            feature[pos,11]=1. if w==O else 0.
                            pos+=1
    return ids[:pos].copy(),feature[:pos].copy()

@njit(cache=True)
def select(at,rr,rank,budget,n,nt):
    """Same coverage rule for both rankers."""
    thermal=np.zeros((n,nt),np.int32);donor=thermal.copy();sink=thermal.copy();spill=thermal.copy()
    selected=np.zeros(len(at),np.bool_)
    out=np.empty(min(budget,len(at)),np.int64);pos=0
    for quota in (1,2,4,8,budget):
        for i in rank:
            if pos==len(out):return out
            if selected[i]:continue
            k,to,ri,old,sj,w=at[i];h=int(rr[ri,0,0]);s=int(rr[sj,0,0])
            if thermal[k,to]>=quota or donor[h,old]>=quota or sink[h,to]>=quota or spill[s,old]>=quota:continue
            out[pos]=i;pos+=1;selected[i]=True
            thermal[k,to]+=1;donor[h,old]+=1;sink[h,to]+=1;spill[s,old]+=1
    assert pos==len(out)
    return out

@njit(cache=True)
def decode(q0,f0,st,par,rr,ids,requested):
    q,f=q0.copy(),f0.copy()
    dt=par[0];saved=0.;moves=0
    for i in range(len(ids)):
        k,to,ri,old,sj,w=ids[i]
        h=int(rr[ri,0,0]);s=int(rr[sj,0,0])
        x=min(requested[i],down_room(q,st,k,to,to+1),st[h,HC]-q[H,h,to],q[H,h,old],
              q[w,s,old],room_path(f,rr[ri],to),room_path(f,rr[sj],old),interval(q,st,h,old,to,dt))
        if x<.05:continue
        q[H,h,old]-=x;q[H,h,to]+=x;q[T,k,to]-=x
        q[w,s,old]-=x
        if w==WW:q[WI,s,old]+=x
        if w==SW:q[SO,s,old]+=x
        for t in range(min(old,to),max(old,to)):q[HQ,h,t]+=dt*x if old<to else -dt*x
        send_path(f,rr[sj],old,x);send_path(f,rr[ri],to,x)
        saved+=dt*x*(st[k,TF]+(par[6] if w==O else par[4]));moves+=1
    return q,f,saved,moves

def get_ctl(net,recipes,rank,ck,r):
    d,c,_,b,_,_=ref.replay(net,recipes,rank,ck,dict(file=r["path"],uuid=r["scenario_id"]),[])
    rr,ix=ref.m.prepare(c,14)
    return d,c,b,rr,ix

def training(aa,ix):
    q,f,g,vv,n,rows=trace(*aa,ix,True)
    ref=move(*aa,ix,True)
    rep=decode(*aa,rows[:,:6].astype(np.int32),rows[:,6])
    assert n==ref[4]==rep[3]
    assert all(np.array_equal(a,b) for a,b in zip((q,f,g),ref[:3]))
    assert all(np.allclose(a,b,rtol=0,atol=1.e-8) for a,b in zip((q,f,g),rep[:3]))
    ids,x=make_atoms(*aa,ix)
    dst={tuple(z[:6].astype(np.int32)):z[6] for z in rows}
    y=np.array([dst.get(tuple(z),0.) for z in ids],np.float32)
    matched=y.sum(dtype=np.float64)*aa[3][0]
    pos=np.flatnonzero(y>0);neg=np.flatnonzero(y==0)
    rng=np.random.default_rng(442)
    ix=np.r_[pos,rng.choice(neg,min(len(neg),max(64,len(pos)*6)),replace=False)]
    return dict(x=x[ix],y=y[ix],matched=float(matched),water=float(vv))

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for name in ("out","checkpoint","dev","test"):
        a.add_argument("--"+name,type=Path,required=True)
    opt=a.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(448);torch.set_num_threads(1);logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=ref.m.a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=ref.m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    pool=dict(dev=json.loads(opt.dev.read_bytes())["test"],test=json.loads(opt.test.read_bytes())["test"])
    assert not {r["scenario_id"] for r in pool["dev"]}&{r["scenario_id"] for r in pool["test"]}
    allx=[];ally=[];match=water=0.
    for i,r in enumerate(pool["dev"]):
        dst=opt.out/(r["scenario_id"]+".npz")
        if not dst.exists():
            _,c,b,rr,ix=get_ctl(net,recipes,rank,ck,r)
            rec=training((b[2],b[4],c.st,c.costs,rr),ix)
            tmp=dst.with_suffix(".tmp.npz");np.savez_compressed(tmp,**rec);tmp.replace(dst)
        with np.load(dst) as z:
            allx.append(z["x"]);ally.append(z["y"]);match+=float(z["matched"]);water+=float(z["water"])
            print("train",i+1,len(z["y"]),int(np.sum(z["y"]>0)),flush=True)
    X=torch.from_numpy(np.concatenate(allx));Y=torch.from_numpy(np.concatenate(ally))
    mu=X.mean(0);sd=X.std(0).clamp(min=.1);XX=(X-mu)/sd
    mod=nn.Sequential(nn.Linear(12,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))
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
        d,c,b,rr,ix=get_ctl(net,recipes,rank,ck,r);aa=(b[2],b[4],c.st,c.costs,rr);m=build_uc_model(d)
        arms={}
        for name in (("fixed","learn","teacher") if i%2==0 else ("teacher","learn","fixed")):
            times=[]
            for j in range(3):
                ta=perf_counter();count=None;used=None
                if name=="teacher":q,f,g,_,n=move(*aa,ix,True)
                else:
                    at,x=make_atoms(*aa,ix);count=len(at)
                    cap0=np.expm1(x[:,0].astype(np.float64));margin=np.expm1(x[:,1].astype(np.float64))
                    if name=="learn":
                        with torch.no_grad():zz=mod((torch.from_numpy(x)-mu)/sd)
                        qty=np.minimum(cap0,np.expm1(np.maximum(zz[:,1].numpy(),0.)))
                        score=qty*margin*torch.sigmoid(zz[:,0]).numpy()
                    else:score=cap0*margin;qty=np.full(len(x),1.e12)
                    sel=select(at,rr,np.argsort(-score,kind="stable"),128,len(c.st),b[2].shape[2])
                    sel=sel[np.argsort(at[sel,1],kind="stable")];used=len(sel)
                    q,f,g,n=decode(*aa,at[sel],qty[sel])
                times.append(perf_counter()-ta)
            assert np.array_equal(q[[SL,U,V]],b[2][[SL,U,V]])
            assert np.array_equal(q[HQ,:,-1],b[2][HQ,:,-1])
            pp=(b[0]-g,b[1],q,b[3],f,b[5])
            arms[name]=dict(metrics(c,pp,float(np.median(times[1:]))),moves=n,proposals=used,candidates=count,audit=p.audit_physical(d,pp,model=m))
        rec=dict(r,base=metrics(c,b,0),**arms);tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print("test",i+1,[(k,round(v["eur"]-rec["base"]["eur"]),v["moves"]) for k,v in arms.items()],flush=True)
    sm=dict(n=len(rows),train_coverage=match/max(1e-12,water),max_audit=max(r[k]["audit"] for r in rows for k in ("teacher","learn","fixed")))
    for u,v in (("learn","fixed"),("learn","teacher"),("fixed","teacher"),("teacher","base")):
        d=sm[u+"_"+v]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r[u][k]-r[v][k] for r in rows])
            d[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),wins=int(np.sum(z< -1.e-6)),losses=int(np.sum(z>1.e-6)),total=float(z.sum()))
    (opt.out/"summary.json").write_text(json.dumps(sm,indent=2));print(json.dumps(sm),flush=True)

if __name__=="__main__":main()
