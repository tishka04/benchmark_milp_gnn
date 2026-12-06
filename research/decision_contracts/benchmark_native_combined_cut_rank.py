"""Same candidate set and exact actual verification counts for learned and physical selectors."""
import argparse
import logging
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from .benchmark_native_combined_cut_teacher import (
    cover, d, start, features, widened_menu, attempt, SL, Q, PQ, DB,
)

ARMS=("physical","bottleneck","distilled")
CAP=8

def fit(dest):
    torch.manual_seed(871631)
    rows=[pair for p in sorted((dest/"train").glob("*.json"))
          for pair in json.loads(p.read_bytes())["rows"]]
    if not rows:
        raise ValueError("No training traces")
    x=np.asarray([a for a,_ in rows],np.float32)
    y=np.asarray([b for _,b in rows],np.float32)
    center=x.mean(0)
    scale=np.maximum(x.std(0),.01)
    xx=torch.from_numpy((x-center)/scale)
    yy=torch.from_numpy(np.log1p(y/1000))
    net=nn.Sequential(nn.Linear(16,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
    optim=torch.optim.AdamW(net.parameters(),lr=.004)
    for _ in range(120):
        idx=torch.randperm(len(x))
        for sub in idx.split(128):
            pred=net(xx[sub]).squeeze(1)
            loss=(nn.functional.smooth_l1_loss(pred,yy[sub],reduction="none")*
                  (1.+(yy[sub]>0).float())).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
    return net.eval(),center,scale

def gate(c,q,arm,student,center,scale):
    menu=widened_menu(c,q)[:64]
    if arm!="physical" and menu:
        x=features(c,q,menu)
        if arm=="distilled":
            with torch.no_grad():
                scores=student(torch.from_numpy((x-center)/scale)).numpy().ravel()
        else:
            # Penalize both total fossil backup need and a single large
            # uncovered hour. Do not equate renewable shortfall with rejection.
            scores=c.costs[0]*x[:,11]*(x[:,1]-x[:,3])+x[:,10]*x[:,12]
        order=np.argsort(-scores,kind="stable")
        menu=[menu[i] for i in order]
    best=q
    best_g=0.
    rd,rb=cover.prepare(c,14),cover.prepare(c,8)
    for a in menu[:CAP]:
        z,g,_=attempt(c,q,a,rd,rb)
        if g>best_g:
            best_g,best=g,z
    return best,len(menu[:CAP])

def main():
    par=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","trace","out"):
        par.add_argument("--"+k,type=Path,required=True)
    arg=par.parse_args()
    arg.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(arg.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    student,center,scale=fit(arg.trace)
    torch.save(dict(net=student.state_dict(),center=torch.from_numpy(center),
                    scale=torch.from_numpy(scale)),arg.out/"student.pt")
    rows=[]
    for i,r in enumerate(json.loads(arg.cohort.read_bytes())["test"]):
        dst=arg.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row=dict(r)
            # Alternate the arms across scenarios; each arm includes loading,
            # original neural policy, common chain, candidate ranking and audit.
            for arm in ARMS[i%3:]+ARMS[:i%3]:
                t=perf_counter()
                data,c,q=start(net,recipes,rank,ck,r)
                model=d.build_uc_model(data)
                t1=perf_counter()
                z,n=gate(c,q,arm,student,center,scale)
                stage=perf_counter()-t1
                audit=d.audit_physical(data,z,model=model)
                full=perf_counter()-t
                assert np.array_equal(q[2][SL],z[2][SL])
                assert np.array_equal(q[2][[Q,PQ,DB],:,-1],z[2][[Q,PQ,DB],:,-1])
                row[arm]=dict(d.metrics(c,z,0.),checks=n,audit=audit,stage_s=stage,full_s=full)
            assert len({row[k]["checks"] for k in ARMS})==1
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1,row["physical"]["checks"],[round(row[k]["eur"]-row["physical"]["eur"]) for k in ARMS],flush=True)
    rep=dict(n=len(rows),actual_checks=[r["physical"]["checks"] for r in rows],
             audit=max(r[k]["audit"] for r in rows for k in ARMS))
    for a,b in (("distilled","physical"),("distilled","bottleneck"),("bottleneck","physical")):
        ab=rep[a+"_vs_"+b]={}
        for m in ("eur","ens","direct_co2_t","stage_s","full_s"):
            xx=np.asarray([r[a][m]-r[b][m] for r in rows])
            ab[m]=dict(med=float(np.median(xx)),p90=float(np.quantile(xx,.9)),
                       total=float(xx.sum()),lower=int(sum(xx< -1.e-6)),higher=int(sum(xx>1.e-6)))
    (arg.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()