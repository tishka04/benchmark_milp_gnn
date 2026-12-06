"""Test nonzero anticipatory storage intents in one pre-existing evaluation slot."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_signal_portfolio import VARIANTS, final, posttail, perturb, guard
from .benchmark_native_decoder import T,U,SL,O,WW,SW,C,B,Q,BP,BE,BR,BC,P,PD,PQ,PP,PE,PR,PC,TF,TM,as_plan
from .benchmark_low_transfer import evaluate


def new_flex_intent(c,raw,y,programmed):
    """Add nonzero storage intents from observed excess and later scarcity, without solver labels."""
    v=y.copy()
    p=raw[2]
    base_supply=np.maximum(0.,p[O]+p[WW]+p[SW])
    supply=base_supply.copy()
    # Read both signs of line headroom to avoid assuming neighboring spill is usable.
    for j,k,l,sg,cap in c.topology:
        j,k,l=int(j),int(k),int(l)
        if k<0:
            continue
        head=np.maximum(0.,cap-sg*raw[4][l])
        back=np.maximum(0.,cap+sg*raw[4][l])
        supply[k]+=np.minimum(base_supply[j],head)
        supply[j]+=np.minimum(base_supply[k],back)
    shortage=p[SL]
    reducible=np.maximum(0.,p[T]-p[U]*c.st[:,TM,None])
    nt=v.shape[1]
    hr=np.arange(nt)
    future=(hr[:,None]<hr[None,:])&(hr[None,:]-hr[:,None]<=8)
    for code,ci,di,si,pi,ei,ri,cycle,eta1,eta2 in (
            (2,C,B,Q,BP,BE,BR,BC,c.costs[7],c.costs[8]),
            (3,P,PD,PQ,PP,PE,PR,PC,c.costs[9],c.costs[10])):
        for j in np.flatnonzero(c.st[:,pi]>.05):
            power,energy,ret=c.st[j,[pi,ei,ri]]
            if min(power,energy,ret,eta1,eta2)<1.e-10:
                continue
            ratio=eta1*eta2*ret**np.maximum(0,hr[None,:]-hr[:,None])
            head=np.maximum(0.,np.minimum(power,(energy-p[si,j])/(c.costs[0]*eta1)))
            cap=np.maximum(0.,np.minimum(power-p[di,j],shortage[j]+reducible[j]))
            # Price served load at the benchmark curtailment value; thermal relief at marginal fuel only.
            w=np.where(shortage[j]>.05,c.costs[3],c.st[j,TF])
            source=np.minimum(supply[j],head)
            bound=cap[None,:]/ratio
            if programmed:
                a=source[:,None]
                amount=np.maximum(0.,a-np.maximum(0.,a-bound))
            else:
                amount=np.minimum(source[:,None],bound)
            score=np.where(future & (p[di,j,:,None]<1.e-8) & (p[ci,j,None,:]<1.e-8),
                           amount*np.maximum(0.,ratio*w[None,:]-c.st[j,cycle]*(1.+ratio)),0.)
            a,b=np.unravel_index(int(np.argmax(score)),score.shape)
            val=amount[a,b]
            if score[a,b]<=1.e-7 or val<.05:
                continue
            v[j,a,code]=max(v[j,a,code],val/power)
            v[j,b,code]=min(v[j,b,code],-val*ratio[a,b]/power)
    return v


def global_preview(c,raw,y,tr,programmed):
    yy=new_flex_intent(c,raw,y,programmed)
    if np.array_equal(yy,y):
        return "no_flex",raw,y
    return "new_flex",d.dispatch(c,yy),yy




def verify(c,recipes,tr,raw,v):
    return final(c,posttail(c,d.tail(c,raw,v,recipes,tr)))


def execute(c,recipes,tr,raw,y,locals_,arm):
    # All arms get the same unedited fallback and same number of long replays.
    z=verify(c,recipes,tr,raw,y)
    if len(locals_)>=2 and arm!="local":
        choice,x,v=global_preview(c,raw,y,tr,arm=="relu")
        if choice=="no_flex":
            proposals=(("local0",*locals_[0]),("local1",*locals_[1]))
        else:
            proposals=(("local0",*locals_[0]),(choice,x,v))
    else:
        proposals=tuple((f"local{k}",*q) for k,q in enumerate(locals_))
    best=z
    best_arm="fallback"
    for name,q,v in proposals:
        w=verify(c,recipes,tr,q,v)
        if guard(c,z,w,True) and w[0]<best[0]-1.e-7:
            best=w
            best_arm=name
    return best,best_arm,len(proposals)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        start=perf_counter()
        data,c,raw,y,tr=d.base(net,r)
        locals_,screens=d.select("batched_learned",c,raw,y,tr,rank,ck["mu"],ck["sd"],"two")
        setup=perf_counter()-start
        builder=d.build_uc_model(data)
        rec=dict(r,screens=screens,slots=len(locals_))
        plans={}
        names=("local","mixed","relu")
        for arm in (names if i%2==0 else names[::-1]):
            times=[]
            for _ in range(4):
                t=perf_counter();w,picked,n=execute(c,recipes,tr,raw,y,locals_,arm);times.append(perf_counter()-t)
            assert n==len(locals_)
            audit=evaluate(data,as_plan(w),model=builder)
            assert not audit["infeasibilities"] and np.isclose(audit["objective"],w[0],rtol=1.e-10,atol=1.e-4)
            plans[arm]=w
            rec[arm]=dict(d.metrics(c,w,setup+float(np.median(times[1:]))),choice=picked,audit=audit["max_violation"])
        u,v,w=(plans[a] for a in names)
        assert all(np.allclose(v[k],w[k],rtol=0.,atol=1.e-8) for k in (2,3,4,5))
        rec["worse_nodes"]=int((v[2][SL]>u[2][SL]+1.e-8).sum())
        rec["reallocated_ens"]=float(np.maximum(0.,v[2][SL]-u[2][SL]).sum()*c.costs[0])
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,rec["slots"],rec["mixed"]["choice"],round(rec["mixed"]["eur"]-rec["local"]["eur"]),flush=True)
    rep=dict(n=len(rows),same_replay_budget=True,swappable_cases=sum(r["slots"]==2 for r in rows),
             worse_nodes_cases=sum(r["worse_nodes"]>0 for r in rows),
             chosen_global=sum(r["mixed"]["choice"] =="new_flex" for r in rows),
             max_audit=max(r[a]["audit"] for r in rows for a in ("local","mixed","relu")))
    for a,b in (("mixed","local"),("relu","mixed")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports","cycle_mwh"):
            z=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                  wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()

