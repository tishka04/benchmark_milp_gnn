"""Test upstream thermal proposals against the complete storage-aware hybrid."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
from contextlib import contextmanager
from . import benchmark_native_joint_queue_salvage as e
from . import benchmark_native_service as service
from .benchmark_native_spill_tree import tree,graph_layer
from .benchmark_native_route_service_tree import route_service
from .benchmark_native_decoder import SL

a=e.a
CAP=e.CAP


@contextmanager
def ranked(mode):
    old=service.step
    examined=[0,0]
    if mode!="control":
        def step(c,y,p,edits,order,k,strict=False):
            topology=tree(c.topology)
            def adjusted(q):
                x,f=q[2].copy(),q[4].copy()
                gain=0.
                if mode=="recut_serve":
                    x,f,gain,_=route_service(x,f,c.topology,c.costs,True)
                moved=graph_layer(x,f,*topology,True)
                obj=q[0]-gain-(c.costs[6]-c.costs[4])*moved*c.costs[0]
                return (obj,x[SL].sum()*c.costs[0],x,q[3],f,q[5])
            base=adjusted(p)
            chosen=(y,p)
            best=base[0]
            for i in order[:k]:
                z=service.apply(y,edits[i]);q=service.dispatch(c,z)
                score=adjusted(q)
                examined[0]+=1
                if service.safe(base,score,strict) and score[0]<best:
                    best=score[0]
                    chosen=(z,q)
            examined[1]+=int(chosen[0] is not y)
            # Return raw q: the same shared downstream execution redoes
            # physics; the recut changes ranking, not the action vocabulary.
            return chosen[0],chosen[1],min(k,len(order))
        service.step=step
    try:
        yield examined
    finally:
        service.step=old


def execute(net,recipes,rank,ck,r,arm):
    with ranked(arm) as exams:
        ans=e.execute(net,recipes,rank,ck,r,"salvage")
    return dict(ans,forecast_shutdown=exams[0],forecast_derate=exams[1])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    records=json.loads(opt.cohort.read_bytes())["test"]
    ids=[r["scenario_id"] for r in records]
    assert len(set(ids))==len(ids)==24
    protocol=dict(ids=ids,script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget=CAP)
    fn=opt.out/"protocol.json"
    if fn.exists():assert json.loads(fn.read_bytes())==protocol
    else:fn.write_text(json.dumps(protocol))
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    arms=("control","recut","recut_serve")
    rows=[]
    for i,it in enumerate(records):
        uid=it["scenario_id"]
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            r=dict(file=it["path"],uuid=uid)
            row={};times={arm:[] for arm in arms}
            for h in range(3):
                j=(i+h)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter()
                    row[arm]=execute(net,recipes,rank,ck,r,arm)
                    times[arm].append(perf_counter()-t)
            for arm in arms:row[arm]["seconds"]=median(times[arm][1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["control"]["eur"]),row[k]["realized_moves"]) for k in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("recut","control"),("recut_serve","control"),("recut_serve","recut")):
        d=rep[arm+"_vs_"+base]={}
        d["same_plan"]=sum(r[arm]["plan"]==r[base]["plan"] for r in rows)
        d["same_menu"]=sum(r[arm]["actions"]==r[base]["actions"] for r in rows)
        for k in ("eur","ens","direct_co2_t","seconds","forecast_shutdown","forecast_derate"):
            x=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),total=float(x.sum()),
                      lower=int((x< -1.e-6).sum()),higher=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()