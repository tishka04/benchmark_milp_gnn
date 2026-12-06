"""Produce solver-free shutdown value traces on separate training/development grids."""
import argparse
import json
import logging
from pathlib import Path
import numpy as np
import torch

from .benchmark_native_shutdown_combined_cut import (
    cover, bridge, d, run, attempt, widened_menu, headrooms,
    T,U,V,TF,TK,TD,TS,TP,TU,O,SL,Q,PQ,DB,
)

def features(c,q,menu):
    x,f=q[2],q[4]
    clean=cover.renewable_cover(x,f,c.topology)
    spare=headrooms(x,c.st)
    aug=x.copy()
    aug[O]+=spare
    joint=cover.renewable_cover(aug,f,c.topology)-spare
    result=[]
    for rank,(k,a,b) in enumerate(menu):
        p=x[T,k,a:b]
        used=np.minimum(p,clean[k,a:b])
        miss=p-used
        margin=joint[k,a:b]-p
        starts=x[V,k,a:b].sum()-(0 if b==x.shape[2] else x[U,k,b]-x[V,k,b])
        result.append([p.sum(),used.sum(),miss.sum(),miss.max(),margin.min(),
                       margin.mean(),p.max(),a,b-a,x.shape[2]-b,starts,
                       c.st[k,TF],c.st[k,TK],c.st[k,TD],c.st[k,TS],rank])
    return np.asarray(result,dtype=np.float32).reshape(-1,16)

def start(net,recipes,rank,ck,r):
    data,c,q=cover.plan(net,recipes,rank,ck,r,"mixed")
    q,*_=cover.apply(c,q,"cover",128)
    q,_=bridge(c,q,4,64)
    q,_=bridge(c,q,8,64)
    q,_=run(c,q,True,16)
    return data,c,q

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("train","dev","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    sets={k:json.loads(getattr(opt,k).read_bytes())["test"] for k in ("train","dev")}
    assert set(r["scenario_id"] for r in sets["train"]).isdisjoint(r["scenario_id"] for r in sets["dev"])
    report={}
    for split,records in sets.items():
        dest=opt.out/split
        dest.mkdir(exist_ok=True)
        rows=[]
        for r in records:
            file=dest/(r["scenario_id"]+".json")
            if file.exists():
                row=json.loads(file.read_bytes())
            else:
                data,c,q=start(net,recipes,rank,ck,r)
                model=d.build_uc_model(data)
                rd,rb=cover.prepare(c,14),cover.prepare(c,8)
                steps=[]
                for stage in range(2):
                    menu=widened_menu(c,q)[:64]
                    xx=features(c,q,menu)
                    before=d.metrics(c,q,0.)
                    for i,action in enumerate(menu):
                        z,g,_=attempt(c,q,action,rd,rb)
                        if g<=0:
                            steps.append([xx[i].tolist(),0.])
                            continue
                        metrics=d.metrics(c,z,0.)
                        assert np.array_equal(q[2][SL],z[2][SL])
                        assert np.array_equal(q[2][[Q,PQ,DB],:,-1],z[2][[Q,PQ,DB],:,-1])
                        gain=before["eur"]-metrics["eur"]
                        assert gain>0 and abs(gain-g)<.01,(gain,g)
                        steps.append([xx[i].tolist(),gain])
                    if stage==0:
                        # Greedy teacher rollout for the first four exact trials;
                        # stage 1 refreshes the common candidate menu.
                        n=0
                        for k,a,b in menu:
                            if not np.all(q[2][U,k,a:b]>.5):
                                continue
                            q,_,_=attempt(c,q,(k,a,b),rd,rb)
                            n+=1
                            if n==4:break
                row=dict(rows=steps,audit=d.audit_physical(data,q,model=model))
                tmp=file.with_suffix(".tmp")
                tmp.write_text(json.dumps(row))
                tmp.replace(file)
            rows.append(row)
            print(split,len(rows),len(row["rows"]),sum(y>0 for _,y in row["rows"]),flush=True)
        report[split]=dict(n=len(rows),rows=sum(len(r["rows"]) for r in rows),
                           positive=sum(y>0 for r in rows for _,y in r["rows"]),
                           contributing_grids=sum(any(y>0 for _,y in r["rows"]) for r in rows),
                           max_audit=max(r["audit"] for r in rows))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()