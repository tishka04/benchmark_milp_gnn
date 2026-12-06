"""Distill which extended checkpoint deserves the single final physical replay."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from .benchmark_native_cache_reinvest import prefixes,tail
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_topology_cache import PathCache,install
from .benchmark_native_decoder import T,U,O,WW,SW,SL,Q,PQ,DB,DS,DX,C,B,P,PD,as_plan
from .benchmark_low_transfer import evaluate


CAPS=(64,96,128)


def start(net,recipes,rank,ck,r):
    data,c,q=s.plan(net,recipes,rank,ck,r,"mixed")
    before,*_=s.apply(c,q,"cover",128)
    snaps,counts=prefixes(c,before,CAPS)
    return data,c,snaps,counts


def features(c,snaps,n,programmed):
    base=snaps[64]
    u=base[2]
    allf=[]
    for cap in (96,128):
        cand=snaps[cap]
        v=cand[2]
        saved=base[0]-cand[0]
        fossil=u[T].sum()-v[T].sum()
        wasted=(u[O]+u[WW]+u[SW]).sum()-(v[O]+v[WW]+v[SW]).sum()
        base_need=u[SL].sum()
        if programmed:
            joint=max(0.,max(0.,base_need)-max(0.,base_need-max(0.,wasted)))
        else:
            joint=min(max(0.,base_need),max(0.,wasted))
        stats=(saved/1.e5,fossil/1.e3,wasted/1.e3,base_need/1.e3,joint/1.e3,
               (u[U].sum()-v[U].sum())/10.,np.abs(base[4]-cand[4]).sum()/1.e4,
               (v[Q].sum()-u[Q].sum())/1.e4,(v[PQ].sum()-u[PQ].sum())/1.e4,
               (v[DB].sum()-u[DB].sum())/1.e3,
               (v[DS].sum()-u[DS].sum())/1.e3,
               (v[DX].sum()-u[DX].sum())/1.e3,
               ((v[C]+v[B]+v[P]+v[PD]).sum()-(u[C]+u[B]+u[P]+u[PD]).sum())/1.e3,
               c.costs[3]/1.e3,c.costs[2]/1.e3,len(c.st)/200.,min(cap,n)/128.)
        allf.append(np.arcsinh(stats))
    return np.asarray(allf,np.float32)


def fit(x,y):
    torch.manual_seed(871635)
    v=torch.tensor(x,dtype=torch.float32)
    yy=torch.tensor(y,dtype=torch.float32)
    mu=v.mean(0);sd=v.std(0).clamp(min=.1)
    net=nn.Sequential(nn.Linear(v.shape[1],20),nn.SiLU(),nn.Linear(20,1))
    optim=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.03)
    w=torch.where(yy>0.,2.,1.)
    for _ in range(220):
        optim.zero_grad()
        pred=net((v-mu)/sd).flatten()
        loss=(w*(pred-yy).pow(2)).mean()
        loss.backward()
        optim.step()
    net.eval()
    return net,mu,sd


def choose(c,snaps,n,arm,student,mu,sd):
    ref=tail(c,snaps[64])
    valid=[j for j in (96,128) if snaps[j] is not snaps[64]]
    if not valid:
        return ref,64,0
    if arm=="teacher":
        candidates=tuple(valid)
    elif arm=="physical":
        candidates=(max(valid,key=lambda j:(snaps[64][0]-snaps[j][0],j)),)
    else:
        with torch.inference_mode():
            h=torch.from_numpy(features(c,snaps,n,arm=="programmed"))
            score=student((h-mu)/sd).flatten().numpy()
        candidates=(max(valid,key=lambda j:(float(score[(j-96)//32]),j)),)
    best=ref
    choice=64
    calls=0
    seen={id(snaps[64])}
    for j in candidates:
        if id(snaps[j]) in seen:
            continue
        seen.add(id(snaps[j]))
        p=tail(c,snaps[j])
        calls+=1
        if guard(c,ref,p,True) and p[0]<best[0]-1.e-7:
            best=p
            choice=j
    return best,choice,calls


def pool(path):
    return json.loads(path.read_bytes())["test"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("train","dev","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    logs=opt.out/"train"
    logs.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    train,dev=pool(opt.train),pool(opt.dev)
    assert not {r["scenario_id"] for r in train}&{r["scenario_id"] for r in dev}
    xs=[];ys=[]
    for i,r in enumerate(train):
        p=logs/(r["scenario_id"]+".json")
        if not p.exists():
            memo=PathCache()
            with install(memo):
                _,c,snaps,n=start(net,recipes,rank,ck,r)
                ref=tail(c,snaps[64])
                target=[]
                for j in (96,128):
                    alt=tail(c,snaps[j])
                    if guard(c,ref,alt,True):
                        target.append(np.log1p(max(0.,ref[0]-alt[0])/1.e4))
                    else:
                        target.append(0.)
                x=features(c,snaps,n,False)
            p.write_text(json.dumps(dict(x=x.tolist(),y=target)),encoding="utf-8")
        item=json.loads(p.read_bytes())
        xs.extend(item["x"]);ys.extend(item["y"])
        print("train",i+1,sum(t>0. for t in item["y"]),flush=True)
    assert any(t>0. for t in ys)
    student,mu,sd=fit(xs,ys)
    torch.save(dict(state=student.state_dict(),mu=mu,sd=sd),opt.out/"checkpoint.pt")
    rows=[]
    for i,r in enumerate(dev):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        names=("teacher","physical","student","programmed")
        rec=dict(r)
        states={}
        for arm in (names if i%2==0 else names[::-1]):
            times=[]
            for _ in range(4):
                t=perf_counter()
                memo=PathCache()
                with install(memo):
                    data,c,snaps,n=start(net,recipes,rank,ck,r)
                    p,cap,calls=choose(c,snaps,n,arm,student,mu,sd)
                times.append(perf_counter()-t)
            states[arm]=p
            rec[arm]=dict(d.metrics(c,p,float(np.median(times[1:]))),cap=cap,full_replays=calls)
        assert rec["student"]["full_replays"]==rec["physical"]["full_replays"]
        assert all(np.array_equal(states["student"][j],states["programmed"][j]) for j in (2,3,4,5))
        m=d.build_uc_model(data)
        audited={}
        for arm in names:
            w=states[arm]
            key=(w[0],w[1])
            match=audited.get(key)
            if match is not None and all(np.array_equal(w[j],match[0][j]) for j in (2,3,4,5)):
                au=match[1]
            else:
                au=evaluate(data,as_plan(w),model=m)
                assert not au["infeasibilities"] and np.isclose(au["objective"],w[0],rtol=1.e-10,atol=1.e-4)
                audited[key]=(w,au)
            rec[arm]["audit"]=au["max_violation"]
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print("dev",i+1,rec["student"]["cap"],round(rec["student"]["eur"]-rec["physical"]["eur"]),flush=True)
    rep=dict(n=len(rows),train_rows=len(xs),positives=sum(y>0. for y in ys))
    for a,b in (("student","physical"),("student","teacher"),("programmed","student")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","full_replays"):
            z=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                  wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()

