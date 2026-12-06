"""Distill demand-deferral cancellation sites at equal zone budgets."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from torch import nn
from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_coverage_echo as e
from .benchmark_native_dr_cancel_screened import undo_screened
from .benchmark_native_hydro_retime import move
from .benchmark_native_storage_thermal_distill import encode
from .benchmark_native_dr_cancel import anchor,prepare,thermal_room,room_path,send_path,reverse_room
from .benchmark_native_decoder import T,U,TF,DS,DX,DB,DA,DR,SL,WW,SW,WI,SO,O


@njit(cache=True)
def undo_mask(q0,f0,b0,st,par,prices,rr,ix,thermal,mask):
    q,f,blocks=q0.copy(),f0.copy(),b0.copy()
    dt,spill,over=par[0],par[4],par[6]
    gain=0.;moves=0;deferred=0.
    n,H=q[T].shape
    eps=.05
    order=np.argsort(-prices)
    by_zone=np.zeros(n)
    for z in range(n):
        if mask is not None and not mask[z]:continue
        for early in range(H-1):
            # Preserve the activated deferral binary and both neighboring ramps.
            if q[DS,z,early]<.1+eps:continue
            low=.1
            r=st[z,DR]
            if early>0:low=max(low,q[DS,z,early-1]-r)
            low=max(low,q[DS,z,early+1]-r)
            for late in range(early+1,H):
                if q[DS,z,early]-low<eps:break
                if q[DX,z,late]<eps:continue
                backlog=min(q[DB,z,early:late])/dt
                if backlog<eps:continue
                for ai in ix[z]:
                    if ai<0 or min(q[DS,z,early]-low,q[DX,z,late])<eps:break
                    sr=rr[ai];j=int(sr[0,0])
                    for wc in (O,WW,SW):
                        if min(q[wc,j,early],room_path(f,sr,early),backlog)<eps:continue
                        for bi in ix[z]:
                            if bi<0 or min(q[DS,z,early]-low,q[DX,z,late],q[wc,j,early])<eps:break
                            lr=rr[bi];k=int(lr[0,0])
                            for gc in (T,WI,SO):
                                if gc==T and not thermal:continue
                                gen=thermal_room(q,st,k,late) if gc==T else q[gc,k,late]
                                if gen<eps:continue
                                value=(over if wc==O else spill)+(st[k,TF] if gc==T else -spill)
                                cap=min(gen,q[DS,z,early]-low,q[DX,z,late],q[wc,j,early],
                                        room_path(f,sr,early),reverse_room(f,lr,late),backlog)
                                if cap<eps:continue
                                for bb in order:
                                    x=min(cap,blocks[z,early,bb])
                                    per=value+prices[bb]
                                    if x<eps or per<=0:continue
                                    q[wc,j,early]-=x
                                    if wc==WW:q[WI,j,early]+=x
                                    if wc==SW:q[SO,j,early]+=x
                                    q[gc,k,late]-=x
                                    if gc==WI:q[WW,k,late]+=x
                                    if gc==SO:q[SW,k,late]+=x
                                    blocks[z,early,bb]-=x
                                    q[DS,z,early]-=x;q[DX,z,late]-=x
                                    for h in range(early,late):
                                        q[DB,z,h]-=dt*x
                                    send_path(f,sr,early,x)
                                    send_path(f,lr,late,-x)
                                    gain+=dt*per*x; deferred+=dt*x;moves+=1;by_zone[z]+=dt*per*x
                                    backlog=min(q[DB,z,early:late])/dt
                                    cap-=x
                                    if cap<eps:break
    return q,f,blocks,gain,moves,deferred,by_zone



@njit(cache=True)
def features(x,f,blocks,st,prices,rr,ix):
    n,H=x[T].shape
    summed=np.empty((n,7))
    charge=np.zeros(n); allowable=np.zeros(n); value=np.zeros(n)
    for z in range(n):
        best=0.; cumulative=0.; recovery=0.; early=0.; shed=0.; paid=0.
        for h in range(H):
            if x[DS,z,h]>.15:
                room=0.
                for ri in ix[z]:
                    if ri<0:break
                    sr=rr[ri];j=int(sr[0,0])
                    room+=max(0.,min(room_path(f,sr,h),x[WW,j,h]+x[SW,j,h]+x[O,j,h]))
                effect=min(x[DS,z,h]-.1,room)
                early+=effect
                cumulative+=effect
            if x[DX,z,h]>.05:
                recovery+=x[DX,z,h]
                best=max(best,min(cumulative,x[DX,z,h]))
            shed+=x[DS,z,h]
            for k in range(len(prices)):
                paid+=blocks[z,h,k]*prices[k]
        charge[z]=early
        allowable[z]=recovery
        value[z]=paid/max(1.e-7,shed)
        summed[z,0]=np.log1p(early);summed[z,1]=np.log1p(recovery)
        summed[z,2]=np.log1p(shed);summed[z,3]=np.log1p(best)
        summed[z,4]=np.log1p(value[z]);summed[z,5]=np.log1p(x[DB,z].max())
        summed[z,6]=np.log1p(st[z,DR])
    return summed,charge,allowable,value

def new_anchor(net,recipes,rank,ck,r):
    data,c,_,q,_,_=e.replay(net,recipes,rank,ck,dict(file=r["path"],uuid=r["scenario_id"]),[])
    return data,c,q

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("dev","test","checkpoint","out"):
        p.add_argument("--"+a,type=Path,required=True)
    p.add_argument("--cap",type=int,default=12)
    o=p.parse_args()
    o.out.mkdir(parents=True,exist_ok=True)
    tr=o.out/"train"
    tr.mkdir(exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.manual_seed(85427)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(o.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    pool=dict(dev=json.loads(o.dev.read_bytes())["test"],test=json.loads(o.test.read_bytes())["test"])
    X=[];Y=[]
    assert not {r["scenario_id"] for r in pool["dev"]}&{r["scenario_id"] for r in pool["test"]}
    for i,r in enumerate(pool["dev"]):
        dst=tr/(r["scenario_id"]+".npz")
        if not dst.exists():
            _,c,q,*_=new_anchor(net,recipes,rank,ck,r)
            rr,ix=e.m.prepare(c,14)
            x,a,b,_=features(q[2],q[4],q[3],c.st,c.dr_cost,rr,ix)
            pred,cap=encode(x,a,b,False)
            *_,savings=undo_mask(q[2],q[4],q[3],c.st,c.costs,c.dr_cost,rr,ix,True,None)
            ids=(cap>.05)
            np.savez_compressed(dst,x=pred[ids],y=savings[ids])
        with np.load(dst) as s0:
            X.append(s0["x"]);Y.append(s0["y"])
        print("train",i+1,flush=True)
    X=torch.from_numpy(np.concatenate(X)).float()
    Y=torch.from_numpy(np.log1p(np.concatenate(Y))).float()
    mu=X.mean(0);sd=X.std(0).clamp(min=.1)
    X=(X-mu)/sd
    model=nn.Sequential(nn.Linear(X.shape[1],24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
    optim=torch.optim.AdamW(model.parameters(),lr=.004)
    for _ in range(35):
        for j in torch.randperm(len(Y)).split(128):
            optim.zero_grad()
            errors=nn.functional.smooth_l1_loss(model(X[j]).flatten(),Y[j],reduction="none")
            loss=(errors*torch.where(Y[j]>1.e-7,3.,1.)).mean()
            loss.backward()
            optim.step()
    model.eval()
    torch.save(dict(state=model.state_dict(),mu=mu,sd=sd),o.out/"checkpoint.pt")
    rows=[]
    arms=("full","physical","student","programmed","student_programmed")
    for i,r in enumerate(pool["test"]):
        dst=o.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q,*_=new_anchor(net,recipes,rank,ck,r)
        builder=d.build_uc_model(data)
        rec=dict(r)
        rx,rf,rg,_,_=move(q[2],q[4],c.st,c.costs,*e.m.prepare(c,14),True)
        control=(q[0]-rg,q[1],rx,q[3],rf,q[5])
        rec["base"]=dict(d.metrics(c,control,0.),reduced_mwh=0.,moves=0,audit=d.audit_physical(data,control,model=builder))
        k=i%len(arms)
        for arm in arms[k:]+arms[:k]:
            times=[]
            for _ in range(4):
                t=perf_counter()
                rr,ix=e.m.prepare(c,14)
                mask=None
                count=None
                if arm!="full":
                    x,a,b,value=features(q[2],q[4],q[3],c.st,c.dr_cost,rr,ix)
                    f,cap=encode(x,a,b,"programmed" in arm)
                    if arm.startswith("student"):
                        with torch.inference_mode():
                            score=model((torch.from_numpy(f)-mu)/sd).flatten().numpy()
                    else:
                        score=cap*value
                    ids=np.flatnonzero(cap>.05)
                    selected=ids[np.argsort(-score[ids],kind="stable")[:o.cap]]
                    count=len(selected)
                    mask=np.zeros(len(cap),dtype=bool)
                    mask[selected]=True
                x,f,b,g,k,shift,sg=undo_mask(q[2],q[4],q[3],c.st,c.costs,c.dr_cost,rr,ix,True,mask)
                dr_arrays=(x,f,b)
                x,f,hg,_,_=move(x,f,c.st,c.costs,rr,ix,True)
                plan=(q[0]-g-hg,q[1],x,b,f,q[5])
                times.append(perf_counter()-t)
                if arm=="full" and len(times)==1:
                    check=undo_screened(q[2],q[4],q[3],c.st,c.costs,c.dr_cost,rr,ix,True)
                    assert all(np.array_equal(u,v) for u,v in zip(dr_arrays,check[:3]))
                    assert abs(g-check[3])<1e-8 and k==check[4]

            rec[arm]=dict(d.metrics(c,plan,float(np.median(times[1:]))),moves=int(k),zones=count,
                         reduced_mwh=float(shift),audit=d.audit_physical(data,plan,model=builder))
        for a,b in (("programmed","physical"),("student_programmed","student")):
            for k in ("eur","ens","direct_co2_t","moves"):
                if abs(rec[a][k]-rec[b][k])>=1.e-6:print("programmed_difference",i+1,a,k,rec[a][k]-rec[b][k],flush=True)
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print("test",i+1,[(a,rec[a]["zones"],round(rec[a]["eur"]-rec["base"]["eur"])) for a in arms],flush=True)
        rows.append(rec)
    rep={"n":len(rows),"cap":o.cap,"train_rows":len(Y),"train_positive":int((Y>1.e-7).sum()),
         "max_audit":max(r[a]["audit"] for r in rows for a in ("base",)+arms)}
    for a,b in (("full","base"),("physical","full"),("student","full"),("student","physical"),
                ("programmed","physical"),("student_programmed","student")):
        ab=rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","reduced_mwh"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            ab[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                       wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (o.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
