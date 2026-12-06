"""Distill a solver-free physical verification queue; relu-program its coverage primitive."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
from torch import nn

from . import benchmark_native_joint_donor_storage as e
from .benchmark_native_decoder import T,U,V,TF,TK,BC,PC,BP,PP,Q,PQ,TM,O
from .benchmark_native_topology_cache import install

WIDTH=48
BUDGET=8


def prepared(net,recipes,rank,ck,item):
    r=dict(file=item["path"],uuid=item["scenario_id"])
    data,c,memo,p,q=e.prefixes(net,recipes,rank,ck,r,"stacked")
    prefix,baseline,bm=e.pick_prefix(c,memo,p,q,data)
    with install(memo):
        acts=e.menu(c,prefix)[:WIDTH]
        rd,rb=e.cover.prepare(c,14),e.cover.prepare(c,8)
    surplus=e.cover.renewable_cover(prefix[2],prefix[4],c.topology)
    return data,c,memo,prefix,baseline,bm,acts,rd,rb,surplus


def features(c,prefix,acts,surplus,programmed):
    x=prefix[2]
    all_cover=np.minimum(x[T],surplus) if not programmed else x[T]-np.maximum(0.,x[T]-surplus)
    res=[]
    H=x.shape[2]
    for k,l,h in acts:
        w=x[T,k,l:h]; cover=all_cover[k,l:h]; miss=w-cover
        v=w.sum()
        res.append((h-l,l/H,h/H,np.log1p(v),cover.sum()/v, np.min(cover/np.maximum(w,1.e-6)),
                    np.log1p(max(0.,miss.max())),np.mean(miss>1.e-6),c.st[k,TF],np.log1p(c.st[k,TK]),
                    np.log1p(c.st[k,TM]),np.log1p(c.st[k,BP]+c.st[k,PP]),x[V,k,l:h].sum(),
                    np.log1p(x[Q,k,l]+x[PQ,k,l]),np.log1p(x[O,k,l:h].sum())))
    return np.asarray(res,dtype=np.float32).reshape(-1,15)


def teacher(bundle):
    _,c,_,prefix,_,_,acts,rd,rb,surplus=bundle
    X=features(c,prefix,acts,surplus,False)
    Y=[np.log1p(e.trial(c,prefix,act,rd,rb,False)[1]) for act in acts]
    return X,np.asarray(Y,dtype=np.float32)


def model():
    return nn.Sequential(nn.Linear(15,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))


def evaluate(bundle,arm,student,center,scale):
    data,c,memo,prefix,base,bm,act,rd,rb,surplus=bundle
    if arm.startswith("student"):
        x=features(c,prefix,act,surplus,arm.endswith("fixed"))
        with torch.no_grad():s=student((torch.from_numpy(x)-center)/scale).reshape(-1).numpy()
        idx=np.argsort(-s,kind="stable")[:BUDGET]
    else:
        idx=np.arange(min(len(act),2*BUDGET if arm=="physical16" else BUDGET))
    best=prefix
    selected=-1
    for j in idx:
        cand,*_=e.trial(c,prefix,act[j],rd,rb,False)
        if cand[0]<best[0]-e.EPS:
            best=cand
            selected=int(j)
    if selected<0:return dict(bm,trials=len(idx),selected=-1)
    z=e.finish(c,best,memo)
    zm=e.a.verify(data,c,z)
    accept=e.dominates(z,zm,base,bm) and zm["eur"]<bm["eur"]-e.EPS
    return dict(zm if accept else bm,trials=len(idx),selected=selected if accept else -1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("train","test","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    tr=[json.loads(opt.train.read_bytes())["test"],json.loads(opt.test.read_bytes())["test"]]
    ids=[{r["scenario_id"] for r in cohort} for cohort in tr]
    assert not ids[0]&ids[1] and list(map(len,ids))==[24,24]
    torch.set_num_threads(1)
    torch.manual_seed(519)
    net,recipes=e.a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=e.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    student=model()
    inputs=lambda it: prepared(net,recipes,rank,ck,it)
    weights=opt.out/"weights.pt"
    if not weights.exists():
        samples=[teacher(inputs(it)) for it in tr[0]]
        X=torch.from_numpy(np.concatenate([x for x,y in samples]))
        Y=torch.from_numpy(np.concatenate([y for x,y in samples]))
        center=X.mean(0);scale=X.std(0).clamp_min(.01)
        Z=(X-center)/scale
        optim=torch.optim.AdamW(student.parameters(),lr=.004)
        for ep in range(160):
            for ix in torch.randperm(len(Y)).split(128):
                guess=student(Z[ix]).reshape(-1)
                loss=(nn.functional.smooth_l1_loss(guess,Y[ix],reduction="none")*(1.+(Y[ix]>0).float())).mean()
                optim.zero_grad();loss.backward();optim.step()
        pack=dict(weights=student.state_dict(), center=center, scale=scale, samples=len(Y), positive=int((Y>0).sum()))
        torch.save(pack,weights)
    ck2=torch.load(weights,weights_only=True)
    student.load_state_dict(ck2["weights"]);student.eval()
    print("teacher",ck2["samples"],ck2["positive"],flush=True)
    axes=("physical8","physical16","student","student_fixed")
    rows=[]
    for i,it in enumerate(tr[1]):
        dst=opt.out/(it["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            times={a:[] for a in axes}
            row={}
            for rep in range(3):
                off=(i+rep)%len(axes)
                for arm in axes[off:]+axes[:off]:
                    t=perf_counter()
                    b=inputs(it)
                    row[arm]=evaluate(b,arm,student,ck2["center"],ck2["scale"])
                    times[arm].append(perf_counter()-t)
            for arm in axes:row[arm]["seconds"]=median(times[arm][1:])
            assert row["physical8"]["trials"]==row["student"]["trials"]==row["student_fixed"]["trials"]
            row["base"]=b[5]
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["physical8"]["eur"])) for k in axes[1:]],flush=True)
    report=dict(n=len(rows),train=ck2["samples"],positive=ck2["positive"])
    for arm,base in (("student","physical8"),("student","physical16"),("student_fixed","student"),("physical8","physical16")):
        report[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","selected"):
            d=np.array([r[arm][k]-r[base][k] for r in rows])
            report[arm+"_vs_"+base][k]=dict(med=float(np.median(d)),p90=float(np.quantile(d,.9)),total=float(d.sum()),
                                          lower=int((d< -1.e-6).sum()),higher=int((d>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()