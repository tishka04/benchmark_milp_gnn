"""Cancel a storage cycle when clean supply can replace the discharge without raising exports."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_storage_cancel import reverse_room,thermal_room,room_path,send_path,WW,SW,WI,SO,C,B,Q,P,PD,PQ,BC,BR,PC,PR,T,U,TF,SL
from .benchmark_native_decoder import O,N,NK,BE,PE
from torch import nn
from .benchmark_native_export_nuclear import nuclear_headroom
from .benchmark_native_anchor_credit_uprate import apply
from .benchmark_native_signal_portfolio import guard

@njit(cache=True)
def cancel_zone(q0,f0,st,par,rr,ix,selected,programmed):
    q,f=q0.copy(),f0.copy()
    dt,spill,over=par[0],par[4],par[6]
    gain=0.;moves=0
    n,H=q[T].shape
    eps=.05
    by_zone=np.zeros(n)
    for z in range(n):
        if not selected[z]:continue
        for kind in range(2):
            if kind==0:
                ch,dis,soc=C,B,Q
                cycle,ret=st[z,BC],st[z,BR]
                ec,ed=par[7],par[8]
            else:
                ch,dis,soc=P,PD,PQ
                cycle,ret=st[z,PC],st[z,PR]
                ec,ed=par[9],par[10]
            for late in range(1,H):
                if q[dis,z,late]<eps:continue
                for early in range(late-1,-1,-1):
                    if q[dis,z,late]<eps:break
                    if q[ch,z,early]<eps:continue
                    ratio=ec*ed*ret**(late-early)
                    if ratio<=0.:continue
                    # Early less generation balances reduced storage load;
                    # later more renewable generation replaces reduced discharge.
                    for ai in ix[z]:
                        if ai<0 or q[ch,z,early]<eps or q[dis,z,late]<eps:break
                        er=rr[ai]; j=int(er[0,0])
                        for gc in (T,WI,SO):

                            available=thermal_room(q,st,j,early) if gc==T else q[gc,j,early]
                            if available<eps:continue
                            saved=st[j,TF] if gc==T else -spill

                            avail=min(q[ch,z,early],q[dis,z,late]/ratio,available,reverse_room(f,er,early))
                            for h in range(early,late):
                                avail=min(avail,q[soc,z,h]/(dt*ec*ret**(h-early)))
                            if avail<eps:continue
                            for ti in ix[z]:
                                if ti<0 or avail<eps:break
                                lr=rr[ti]; k=int(lr[0,0])
                                for sc in (WW,SW,O,N):

                                    replacement=nuclear_headroom(q,st,k,late) if sc==N else q[sc,k,late]
                                    per=cycle*(1+ratio)+saved+ratio*(-st[k,NK] if sc==N else over if sc==O else spill)
                                    if per<=0:continue
                                    cap=min(replacement/ratio,room_path(f,lr,late)/ratio)
                                    if programmed:
                                        # Fixed ReLU cell: W1=((1,0),(1,-1)), W2=(1,-1), b=0.
                                        amount=max(0.,avail-max(0.,avail-cap))
                                    else:
                                        amount=min(avail,cap)
                                    if amount<eps:continue
                                    a=amount*ratio
                                    q[gc,j,early]-=amount
                                    if gc==WI:q[WW,j,early]+=amount
                                    if gc==SO:q[SW,j,early]+=amount
                                    q[sc,k,late]+=a if sc==N else -a
                                    if sc==WW:q[WI,k,late]+=a
                                    if sc==SW:q[SO,k,late]+=a
                                    q[ch,z,early]-=amount
                                    q[dis,z,late]-=a
                                    for h in range(early,late):
                                        q[soc,z,h]-=dt*ec*amount*ret**(h-early)
                                    send_path(f,er,early,-amount)
                                    send_path(f,lr,late,a)
                                    avail-=amount; moves+=1;gain+=dt*per*amount;by_zone[z]+=dt*per*amount
                                    if avail<eps:break
    return q,f,gain,moves,by_zone





@njit(cache=True)
def physical_features(x,f,st,rr,ix):
    n,H=x[T].shape
    features=np.zeros((n,7))
    proxy=np.zeros(n)
    for z in range(n):
        best,cumulative,later,late_total,clean_only=0.,0.,0.,0.,0.
        cycle=max(st[z,BC],st[z,PC])
        for h in range(H):
            dis=x[B,z,h]+x[PD,z,h]
            if dis>.05 and cumulative>.05:
                room,extra=0.,0.
                for ri in ix[z]:
                    if ri<0:break
                    sr=rr[ri];j=int(sr[0,0]);cap=room_path(f,sr,h)
                    vre=max(0.,x[WW,j,h]+x[SW,j,h])
                    extra+=max(0.,min(cap,vre+x[O,j,h]+nuclear_headroom(x,st,j,h))-min(cap,vre))
                    room+=max(0.,min(cap,vre))
                allroom=room+extra
                u=min(dis,cumulative,allroom)
                best=max(best,u)
                later+=u
                clean_only+=min(dis,cumulative,extra)
            cumulative+=x[C,z,h]+x[P,z,h]
            late_total+=dis
        proxy[z]=later*cycle
        features[z,0]=np.log1p(cumulative)
        features[z,1]=np.log1p(late_total)
        features[z,2]=np.log1p(later)
        features[z,3]=np.log1p(best)
        features[z,4]=np.log1p(cycle)
        features[z,5]=np.log1p(clean_only)
        features[z,6]=np.log1p(max(st[z,BE],st[z,PE]))
    return features,proxy

def base(net,recipes,rank,ck,r):
    memo=b.PathCache()
    data,c,q=b.base_plan(net,recipes,rank,ck,r,memo)
    q=b.extend(c,q,14,memo)
    t,_,_=b.apply_tree(c,q,False)
    q,_,_=b.policy(c,q,memo(c,14),memo(c,4),"bridge",t)
    return data,c,apply(c,q,"either")[0],memo(c,4)

def score_net():
    return nn.Sequential(nn.Linear(7,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))

def train(X,Y):
    torch.manual_seed(22075)
    a=torch.tensor(np.concatenate(X),dtype=torch.float32)
    y=torch.tensor(np.concatenate(Y),dtype=torch.float32)
    mu=a.mean(0);sd=a.std(0).clamp_min(.01)
    a=(a-mu)/sd
    model=score_net(); opt=torch.optim.AdamW(model.parameters(),lr=.004)
    gen=torch.Generator().manual_seed(43729)
    for epoch in range(90):
        for j in torch.randperm(len(a),generator=gen).split(256):
            v=model(a[j])[:,0]
            loss=((v-torch.log1p(y[j]))**2 * (1.+(y[j]>0).float())).mean()
            opt.zero_grad();loss.backward();opt.step()
    return dict(weights=model.state_dict(),mu=mu,sd=sd)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("train","dev","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    (opt.out/"train").mkdir(exist_ok=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    tr=json.loads(opt.train.read_bytes())["test"]
    dev=json.loads(opt.dev.read_bytes())["test"]
    assert not {r["scenario_id"] for r in tr} & {r["scenario_id"] for r in dev}
    X=[];Y=[]
    path=opt.out/"weights.pt"
    if not path.exists():
        for i,r in enumerate(tr):
            dst=opt.out/"train"/(r["scenario_id"]+".npz")
            if dst.exists():
                with np.load(dst,allow_pickle=False) as rec:f,g=rec["features"],rec["zone_gain"]
            else:
                _,c,q,paths=base(net,recipes,rank,ck,r)
                f,_=physical_features(q[2],q[4],c.st,*paths)
                *_,g=cancel_zone(q[2],q[4],c.st,c.costs,*paths,np.ones(len(f),dtype=np.bool_),False)
                tmp=dst.with_suffix(".tmp.npz")
                np.savez(tmp,features=f,zone_gain=g);tmp.replace(dst)
            X.append(f);Y.append(g)
            print("train",i+1,sum(g>0),flush=True)
        w=train(X,Y)
        tmp=path.with_suffix(".tmp");torch.save(w,tmp);tmp.replace(path)
        (opt.out/"training.json").write_text(json.dumps(dict(zones=sum(map(len,Y)),positive=int(sum(sum(y>0) for y in Y)))))
    w=torch.load(path,weights_only=True)
    model=score_net();model.load_state_dict(w["weights"]);model.eval()
    arms=("teacher","physical","student","weights","student_weights")
    rows=[]
    for i,r in enumerate(dev):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,q,paths=base(net,recipes,rank,ck,r)
            m=b.d.build_uc_model(data)
            row=dict(r,base=b.validate(data,c,q,m,0.))
            times={a:[] for a in arms}; outputs={}
            for rep in range(4):
                for a in (arms if (i+rep)%2==0 else arms[::-1]):
                    t=perf_counter()
                    if a=="teacher":
                        selected=np.ones(len(c.st),dtype=np.bool_)
                    else:
                        f,proxy=physical_features(q[2],q[4],c.st,*paths)
                        eligible=np.flatnonzero(proxy>1.e-10)
                        if a in ("student","student_weights") and len(eligible):
                            with torch.inference_mode():
                                score=model((torch.tensor(f,dtype=torch.float32)-w["mu"])/w["sd"]).numpy()[:,0]
                        else:
                            score=proxy
                        order=eligible[np.argsort(-score[eligible],kind="stable")[:16]]
                        selected=np.zeros(len(f),dtype=np.bool_);selected[order]=True
                    x,fx,g,k,_=cancel_zone(q[2],q[4],c.st,c.costs,*paths,selected,a in ("weights","student_weights"))
                    ww=(q[0]-g,q[1],x,q[3],fx,q[5])
                    times[a].append(perf_counter()-t)
                    outputs[a]=(ww,k,int(selected.sum()))
            for a,a0 in (("weights","physical"),("student_weights","student")):
                assert all(np.allclose(x,y,atol=1.e-7,rtol=0.) for x,y in zip(outputs[a][0],outputs[a0][0]))
            for a,(ww,k,n) in outputs.items():
                assert guard(c,q,ww,True)
                row[a]=dict(b.validate(data,c,ww,m,median(times[a][1:])),moves=int(k),zones=n)
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print("dev",i+1,[(a,row[a]["zones"],round(row[a]["eur"]-row["base"]["eur"])) for a in arms],flush=True)
    out=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in arms))
    for a,a0 in (("student","physical"),("student","teacher"),("physical","teacher"),("weights","physical"),("student_weights","student")):
        rr=out[a+"__"+a0]={}
        for k in ("eur","ens","direct_co2_t","seconds","cycle_mwh"):
            v=np.array([r[a][k]-r[a0][k] for r in rows])
            rr[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                       lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(out,indent=2))
    print(out,flush=True)

if __name__=="__main__":
    main()
