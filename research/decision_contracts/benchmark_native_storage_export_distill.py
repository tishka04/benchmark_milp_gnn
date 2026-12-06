"""Distill the reverse-export teacher's target selection with an independent feasibility decoder."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
import torch
from torch import nn

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_bridge_dr as shutdown
from .benchmark_native_dr_service import recover_service
from .benchmark_native_storage_export import shift_export
from .benchmark_native_storage_export_reverse import reverse_export
from .benchmark_native_commit_route import room_path, send_path
from .benchmark_native_route_service_tree import clipmin
from .benchmark_native_decoder import SL,T,U,O,WW,SW,WI,SO,C,B,Q,BM,P,PD,PQ,PM,BP,BE,BC,BR,PP,PE,PC,PR,DB,as_plan
from .benchmark_low_transfer import evaluate


@njit(cache=True)
def masked_reverse(q0,f0,m0,st,par,rr,ix,root,mask,programmed):
    q,f,m=q0.copy(),f0.copy(),m0.copy()
    dt,price,spill,over,market_cap=par[0],par[2],par[4],par[6],par[12]
    eps=.05
    H=q.shape[2]
    target_gain=np.zeros(q[T].shape)
    sold=0.
    gain=0.
    moves=0
    for early in range(H-1):
        if m[0,early]>1.e-9 or market_cap-m[1,early]<eps:
            continue
        for ri in ix[root]:
            if ri<0 or market_cap-m[1,early]<eps:
                break
            dest=rr[ri];z=int(dest[0,0])
            if not mask[z,early]:
                continue
            room=room_path(f,dest,early)
            if room<eps:
                continue
            for kind in range(2):
                if kind==0:
                    ch,dis,soc,mode,pi,ei,ci,rt=C,B,Q,BM,BP,BE,BC,BR
                    ec,ed=par[7],par[8]
                else:
                    ch,dis,soc,mode,pi,ei,ci,rt=P,PD,PQ,PM,PP,PE,PC,PR
                    ec,ed=par[9],par[10]
                if st[z,pi]<eps or st[z,ei]<eps or q[ch,z,early]>1.e-9:
                    continue
                power,cycle,ret=st[z,pi],st[z,ci],st[z,rt]
                if min(ec,ed,ret)<=0.:
                    continue
                for late in range(early+1,H):
                    head=min(power-q[dis,z,early],room,market_cap-m[1,early])
                    if head<eps:
                        break
                    if q[dis,z,late]>1.e-9:
                        continue
                    ratio=ret**(late-early)/(ec*ed)
                    if ratio<1.e-12:
                        continue
                    cap=min(head,(power-q[ch,z,late])/ratio)
                    for h in range(early,late):
                        cap=min(cap,max(0.,q[soc,z,h])*ed/(dt*ret**(h-early)))
                    if cap<eps:
                        continue
                    for ri1 in ix[z]:
                        if ri1<0 or cap<eps:
                            break
                        source=rr[ri1];j=int(source[0,0])
                        available=room_path(f,source,late)
                        for si in (O,WW,SW):
                            x=clipmin(cap,max(0.,min(q[si,j,late],available))/ratio,programmed)
                            saved=-price+ratio*(over if si==O else spill)-cycle*(1.+ratio)
                            if x<eps or saved<=0.:
                                continue
                            charge=x*ratio
                            q[si,j,late]-=charge
                            if si==WW:
                                q[WI,j,late]+=charge
                            if si==SW:
                                q[SO,j,late]+=charge
                            q[ch,z,late]+=charge
                            q[dis,z,early]+=x
                            q[mode,z,late]=1.
                            q[mode,z,early]=0.
                            for h in range(early,late):
                                q[soc,z,h]-=dt*x*ret**(h-early)/ed
                            m[1,early]+=x
                            m[2,early]=0.
                            send_path(f,source,late,charge)
                            send_path(f,dest,early,x)
                            cap-=x
                            room-=x
                            available-=charge
                            gain+=dt*x*saved
                            target_gain[z,early]+=dt*x*saved
                            sold+=dt*x
                            moves+=1
                            if cap<eps:
                                break
    return q,f,m,gain,sold,moves,target_gain


@njit(cache=True)
def features(q,f,m,st,par,rr,ix,root):
    n,H=q[T].shape
    before=np.zeros((n,H))
    loss=np.zeros((n,H))
    for ri in ix[root]:
        if ri<0:break
        z=int(rr[ri,0,0])
        for h in range(1,H):
            for rj in ix[z]:
                if rj<0:break
                r=rr[rj];j=int(r[0,0])
                room=max(0.,room_path(f,r,h))
                v=min(room,q[O,j,h]+q[WW,j,h]+q[SW,j,h])
                before[z,h]+=v
                loss[z,h]+=min(v,max(0.,q[O,j,h]))
    ids=np.empty((n*H,2),np.int64)
    x=np.zeros((n*H,10))
    bound=np.zeros(n*H)
    marg=np.zeros(n*H)
    cnt=0
    dt,price,spill,over,market_cap=par[0],par[2],par[4],par[6],par[12]
    for h in range(H-1):
        if m[0,h]>1.e-9 or market_cap-m[1,h]<.05:
            continue
        for ri in ix[root]:
            if ri<0:break
            r=rr[ri];z=int(r[0,0])
            room=min(market_cap-m[1,h],room_path(f,r,h))
            if room<.05:continue
            solo=0.
            euro=0.
            total=0.
            nopp=0
            near=H-h
            max_soc=0.
            max_next=0.
            for kind in range(2):
                if kind==0:
                    ch,dis,soc,pi,ei,ci,rt=C,B,Q,BP,BE,BC,BR
                    ec,ed=par[7],par[8]
                else:
                    ch,dis,soc,pi,ei,ci,rt=P,PD,PQ,PP,PE,PC,PR
                    ec,ed=par[9],par[10]
                if st[z,pi]<.05 or st[z,ei]<.05 or q[ch,z,h]>1.e-9:
                    continue
                power,cycle,ret=st[z,pi],st[z,ci],st[z,rt]
                if min(ec,ed,ret)<=0.:continue
                head=min(room,power-q[dis,z,h])
                max_soc=max(max_soc,q[soc,z,h])
                for late in range(h+1,H):
                    head=min(head,max(0.,q[soc,z,late-1])*ed/(dt*ret**(late-1-h)))
                    if head<.05:break
                    if q[dis,z,late]>1.e-9 or before[z,late]<.05:
                        continue
                    ratio=ret**(late-h)/(ec*ed)
                    if ratio<1.e-12:continue
                    cap=min(head,(power-q[ch,z,late])/ratio,before[z,late]/ratio)
                    cost=max(over if loss[z,late]>0. else spill,spill)
                    saved=-price+ratio*cost-cycle*(1.+ratio)
                    if cap<.05 or saved<=0.:continue
                    solo=max(solo,cap)
                    euro=max(euro,cap*saved)
                    total+=cap
                    nopp+=1
                    near=min(near,late-h)
                    max_next=max(max_next,before[z,late])
            if not nopp:continue
            ids[cnt,0]=z;ids[cnt,1]=h
            x[cnt,:]=(np.log1p(room),np.log1p(max_soc),np.log1p(total),np.log1p(nopp),
                       near/H,h/H,np.log1p(m[1,h]),np.log1p(max_next),
                       np.log1p(st[z,BP]+st[z,PP]),np.log1p(euro))
            bound[cnt]=solo; marg[cnt]=room
            cnt+=1
    return ids[:cnt],x[:cnt],bound[:cnt],marg[:cnt]


def encode(x,a,b,programmed):
    exact=np.maximum(0., a-np.maximum(0.,a-b)) if programmed else np.minimum(a,b)
    return np.column_stack((x,np.log1p(exact))).astype(np.float32)


def model(n):
    return nn.Sequential(nn.Linear(n,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))


def base(net,recipes,rank,ck,r):
    data,c,q=s.plan(net,recipes,rank,ck,r,"mixed");q,*_=s.apply(c,q,"cover",128)
    q,*_=shutdown.combined(c,q,64)
    q,*_=recover_service(c,q,8,True)
    root=int(c.topology[-1,0])
    rr,ix=s.prepare(c,8)
    x,f,m,g,_=shift_export(q[2],q[4],q[5],c.st,c.costs,rr,ix,root)
    return data,c,(q[0]-g,q[1],x,q[3],f,m),rr,ix,root


def rows_for(path):
    return json.loads(path.read_bytes())["test"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("train","dev","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    parser.add_argument("--cap",type=int,default=8)
    parser.add_argument("--frozen",type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    tr_dir=opt.out/"train"
    tr_dir.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(7091)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    tr,dev=rows_for(opt.train),rows_for(opt.dev)
    assert not {r["scenario_id"] for r in tr}&{r["scenario_id"] for r in dev}
    if opt.frozen:
        cfg=torch.load(opt.frozen,weights_only=True)
        mu,sd=cfg["mu"],cfg["sd"]
        mlp=model(len(mu))
        mlp.load_state_dict(cfg["state"])
        mlp.eval()
        assert opt.cap==cfg["cap"]
        train_n=cfg["n"];positive=cfg["positive"];coverage=cfg["coverage"]
    else:
        features_all=[];targets=[]
        gains_covered=0.
        gains_total=0.
        for i,r in enumerate(tr):
            dst=tr_dir/(r["scenario_id"]+".npz")
            if not dst.exists():
                _,c,q,rr,ix,root=base(net,recipes,rank,ck,r)
                ids,x,a,b=features(q[2],q[4],q[5],c.st,c.costs,rr,ix,root)
                allmask=np.ones(q[2][T].shape,np.bool_)
                masked=masked_reverse(q[2],q[4],q[5],c.st,c.costs,rr,ix,root,allmask,False)
                teacher=reverse_export(q[2],q[4],q[5],c.st,c.costs,rr,ix,root,False)
                assert all(np.array_equal(teacher[k],masked[k]) for k in range(3)) and teacher[3:]==masked[3:6]
                kept=masked[6][ids[:,0],ids[:,1]].sum()
                assert kept<=masked[3]+1.e-6
                tmp=dst.with_suffix(".tmp")
                with tmp.open("wb") as file:
                    np.savez(file,x=encode(x,a,b,False),target=np.log1p(masked[6][ids[:,0],ids[:,1]]),kept=kept,potential=masked[3])
                tmp.replace(dst)
            r0=np.load(dst)
            gains_covered+=float(r0["kept"]);gains_total+=float(r0["potential"])
            features_all.append(r0["x"]);targets.append(r0["target"])
            print("train",i+1,len(r0["target"]),int((r0["target"]>0).sum()),flush=True)
        X=torch.from_numpy(np.concatenate(features_all)); Y=torch.from_numpy(np.concatenate(targets)).float()
        assert len(X)>0 and (Y>0.).any()
        mu=X.mean(0);sd=X.std(0).clamp(min=.1)
        mlp=model(X.shape[1])
        optim=torch.optim.AdamW(mlp.parameters(),lr=.004)
        w=torch.where(Y>0.,2.,1.)
        for _ in range(220):
            optim.zero_grad()
            y=mlp((X-mu)/sd).squeeze(1)
            loss=(w*(y-Y).pow(2)).mean()
            loss.backward()
            optim.step()
        mlp.eval()
        train_n=len(X);positive=int((Y>0.).sum())
        coverage=gains_covered/gains_total if gains_total else 0.
        torch.save(dict(state=mlp.state_dict(),mu=mu,sd=sd,cap=opt.cap,n=train_n,positive=positive,coverage=coverage),opt.out/"distill.pt")
    rows=[]
    for i,r in enumerate(dev):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q,rr,ix,root=base(net,recipes,rank,ck,r)
        builder=d.build_uc_model(data)
        rec=dict(r,forward=d.metrics(c,q,0.))
        names=("teacher","physical","student","programmed")
        for arm in (names if i%2==0 else names[::-1]):
            times=[]
            for _ in range(5):
                t=perf_counter()
                if arm=="teacher":
                    a=reverse_export(q[2],q[4],q[5],c.st,c.costs,rr,ix,root,False)
                else:
                    ids,x,u,v=features(q[2],q[4],q[5],c.st,c.costs,rr,ix,root)
                    if arm=="physical":
                        scores=x[:,9]
                    else:
                        with torch.inference_mode():
                            y=torch.from_numpy(encode(x,u,v,arm=="programmed"))
                            scores=mlp((y-mu)/sd).squeeze(1).numpy()
                    keep=ids[np.argsort(-scores,kind="stable")[:opt.cap]]
                    mask=np.zeros(q[2][T].shape,np.bool_)
                    mask[keep[:,0],keep[:,1]]=True
                    a=masked_reverse(q[2],q[4],q[5],c.st,c.costs,rr,ix,root,mask,arm=="programmed")
                times.append(perf_counter()-t)
            xx,ff,mm,g,mwh,n=a[:6]
            assert np.array_equal(xx[[SL,T,U]],q[2][[SL,T,U]]) and np.array_equal(mm[0],q[5][0])
            assert np.array_equal(xx[[Q,PQ,DB],:,-1],q[2][[Q,PQ,DB],:,-1])
            z=(q[0]-g,q[1],xx,q[3],ff,mm)
            au=evaluate(data,as_plan(z),model=builder)
            assert not au["infeasibilities"] and np.isclose(au["objective"],z[0],rtol=1.e-10,atol=1.e-5)
            rec[arm]=dict(d.metrics(c,z,float(np.median(times[1:]))),mwh=mwh,moves=n,audit=au["max_violation"])
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print("dev",i+1,[(a,round(rec[a]["eur"]-rec["forward"]["eur"])) for a in names],flush=True)
    rep=dict(n=len(rows),train_records=train_n,positive=positive,teacher_gain_coverage=coverage,cap=opt.cap)
    for a,b in (("teacher","forward"),("physical","teacher"),("student","physical"),("student","teacher"),("programmed","student")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_exports"):
            z=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                  wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()

