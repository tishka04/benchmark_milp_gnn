"""Learn an ordering of ramp-shaped shutdowns with fixed actual checks and no solver labels."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
from torch import nn
from .benchmark_native_combined_cut_teacher import start
from .benchmark_native_shutdown_ramp_spare import (
    cover, d, continuation, new_menu, edge_attempt, headrooms,
    T,U,V,TF,TK,TD,TS,O,SL,Q,PQ,DB,
)

ARMS=("physical","bottleneck","distilled")

def state(net,recipes,rank,ck,r):
    data,c,q=start(net,recipes,rank,ck,r)
    q,_=continuation(c,q,True,16)
    q,st=continuation(c,q,True,16)
    return data,c,q,min(4,16-st["checks"])

def features(c,q,menu):
    x,f=q[2],q[4]
    clean=cover.renewable_cover(x,f,c.topology)
    spare=headrooms(x,c.st)
    aug=x.copy();aug[O]+=spare
    joint=cover.renewable_cover(aug,f,c.topology)-spare
    rec=[]
    for i,(k,a,b) in enumerate(menu):
        p=x[T,k,a:b]
        td,ts=c.st[k,TD],c.st[k,TS]
        l=max(0.,x[T,k,a-1]-td*x[U,k,a-1]) if a else 0.
        r=max(0.,x[T,k,b]-ts*x[U,k,b]) if b<x.shape[2] else 0.
        used=np.minimum(p,clean[k,a:b])
        miss=p-used
        starts=x[V,k,a:b].sum()-(x[U,k,b]-x[V,k,b] if b<x.shape[2] else 0.)
        rec.append([p.sum(),used.sum(),miss.sum(),miss.max(),
                    (joint[k,a:b]-p).min(),l,r,
                    clean[k,a-1]-l if a else 0.,clean[k,b]-r if b<x.shape[2] else 0.,
                    a,b-a,starts,c.st[k,TF],c.st[k,TK],i])
    return np.asarray(rec,dtype=np.float32).reshape(-1,15)

def labels(c,q):
    # To learn beyond the greedy four, obtain candidate values by executing
    # each counterfactual from the same frozen state, never from HiGHS.
    menu=new_menu(c,q)[:64]
    xx=features(c,q,menu)
    rd,rb=cover.prepare(c,14),cover.prepare(c,8)
    return [[x.tolist(),edge_attempt(c,q,a,rd,rb)[1]] for x,a in zip(xx,menu)]

def net15():
    return nn.Sequential(nn.Linear(15,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))

def train(rows):
    assert rows and any(y>0 for _,y in rows), "No positive teacher traces"
    torch.manual_seed(871631)
    x=np.asarray([a for a,_ in rows],np.float32)
    y=torch.from_numpy(np.log1p(np.asarray([b for _,b in rows],np.float32)/1000))
    mean=x.mean(0)
    scale=np.maximum(x.std(0),.01)
    f=torch.from_numpy((x-mean)/scale)
    net=net15()
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    for _ in range(160):
        for i in torch.randperm(len(x)).split(128):
            t=net(f[i]).flatten()
            loss=(nn.functional.smooth_l1_loss(t,y[i],reduction="none")*(1+(y[i]>0))).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(),mean,scale

def gate(c,q,cap,arm,student,mu,scale):
    if cap==0:
        return q,0,0
    menu=new_menu(c,q)[:64]
    if not menu:
        return q,0,0
    if arm!="physical":
        x=features(c,q,menu)
        if arm=="distilled":
            with torch.no_grad():
                scores=student(torch.from_numpy((x-mu)/scale)).numpy().ravel()
        else:
            scores=(x[:,1]+x[:,5]+x[:,6]-x[:,3])*x[:,12]*c.costs[0]+x[:,11]*x[:,13]
        menu=[menu[i] for i in np.argsort(-scores,kind="stable")]
    rd,rb=cover.prepare(c,14),cover.prepare(c,8)
    z=q
    best=0.
    for a in menu[:cap]:
        zz,g=edge_attempt(c,q,a,rd,rb)
        if g>best:
            z,best=zz,g
    return z,len(menu[:cap]),len(menu)

def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("train","dev","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    tr=[json.loads(getattr(opt,k).read_bytes())["test"] for k in ("train","dev")]
    assert set(r["scenario_id"] for r in tr[0]).isdisjoint(r["scenario_id"] for r in tr[1])
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    folder=opt.out/"train"
    folder.mkdir(exist_ok=True)
    yy=[]
    for i,r in enumerate(tr[0]):
        path=folder/(r["scenario_id"]+".json")
        if path.exists():
            rec=json.loads(path.read_bytes())
        else:
            _,c,q,_=state(net,recipes,rank,ck,r)
            rec=labels(c,q)
            save(path,rec)
        yy.extend(rec)
        print("train",i+1,len(rec),sum(y>0 for _,y in rec),flush=True)
    student,mu,scale=train(yy)
    torch.save(dict(net=student.state_dict(),center=torch.from_numpy(mu),
                    scale=torch.from_numpy(scale)),opt.out/"student.pt")
    rows=[]
    for i,r in enumerate(tr[1]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,q,cap=state(net,recipes,rank,ck,r)
            model=d.build_uc_model(data)
            row=dict(r,stages={})
            tt={k:[] for k in ARMS}
            for h in range(5):
                off=(i+h)%len(ARMS)
                for k in ARMS[off:]+ARMS[:off]:
                    t=perf_counter()
                    z,n,m=gate(c,q,cap,k,student,mu,scale)
                    tt[k].append(perf_counter()-t)
                    if h==0:
                        assert np.array_equal(z[2][SL],q[2][SL])
                        assert np.array_equal(z[2][[Q,PQ,DB],:,-1],q[2][[Q,PQ,DB],:,-1])
                        row["stages"][k]=dict(d.metrics(c,z,0.),checks=n,menu=m,
                                               audit=d.audit_physical(data,z,model=model))
            assert len({row["stages"][k]["checks"] for k in ARMS})==1
            for k in ARMS:
                row["stages"][k]["stage_s"]=median(tt[k][1:])
            save(dst,row)
        rows.append(row["stages"])
        print("dev",i+1,row["stages"]["physical"]["checks"],[round(row["stages"][k]["eur"]-row["stages"]["physical"]["eur"]) for k in ARMS],flush=True)
    rep=dict(n=len(rows),train_rows=len(yy),positives=sum(y>0 for _,y in yy),
             checks=sum(r["physical"]["checks"] for r in rows),
             possible_ranking=sum(r["physical"]["menu"]>r["physical"]["checks"]>0 for r in rows),
             audit=max(r[k]["audit"] for r in rows for k in ARMS))
    for a in ("bottleneck","distilled"):
        rep[a]={}
        for m in ("eur","ens","direct_co2_t","stage_s"):
            zz=np.array([r[a][m]-r["physical"][m] for r in rows])
            rep[a][m]=dict(med=float(np.median(zz)),p90=float(np.quantile(zz,.9)),
                           total=float(zz.sum()),lower=int(sum(zz< -1.e-6)),higher=int(sum(zz>1.e-6)))
    save(opt.out/"summary.json",rep)
    print(rep,flush=True)

if __name__=="__main__":
    main()