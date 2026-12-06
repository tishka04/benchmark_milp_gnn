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
from .benchmark_native_decoder import U,SL

a=e.a
CAP=e.CAP


@contextmanager
def echoed(windows):
    raw=a.d.base
    affected=[0]
    if windows:
        def inject(net,r):
            data,c,q,y,tr=raw(net,r)
            y=y.copy()
            for k,l,h in windows:
                affected[0]+=int(np.count_nonzero(q[2][U,k,l:h]>.5))
                y[k,l:h,0]=-2.
            return data,c,a.d.dispatch(c,y),y,tr
        a.d.base=inject
    try:
        yield affected
    finally:
        a.d.base=raw


def build(net,recipes,rank,ck,r,windows,cap):
    with echoed(windows) as changed:
        data,c,memo,p,q=e.prefixes(net,recipes,rank,ck,r,"stacked")
    metrics=lambda z:a.d.metrics(c,z,0.)
    prefix,best,bm=e.selection(c,memo,p,q,metrics)
    selected=[]
    trials=0
    actions=[]
    if cap:
        with e.install(memo):
            rd,rb=e.cover.prepare(c,14),e.cover.prepare(c,8)
            actions=e.fast_menu(c,prefix,*rd,False,4*CAP)
        w=prefix
        for act in actions:
            if trials>=cap:break
            k,l,h=act
            if not np.all(w[2][U,k,l:h]>.5):continue
            trials+=1
            z,*_=e.trial(c,w,act,rd,rb,False)
            if z[0]<w[0]-e.EPS:
                w=z;selected.append(act)
        if w is not prefix:
            z=e.finish(c,w,memo)
            zm=metrics(z)
            if e.dominates(z,zm,best,bm) and zm["eur"]<bm["eur"]-e.EPS:
                best,bm=z,zm
            else:
                selected=[]
    return data,c,best,bm,selected,changed[0],trials,actions


def execute(net,recipes,rank,ck,r,arm):
    data,c,best,score,actions,_,trials,menu=build(net,recipes,rank,ck,r,[],CAP)
    proposal_cost_delta=0.
    proposed=accepted=edits=0
    if actions and arm!="control":
        proposed=1
        data2,c2,best2,score2,additional,edits,extra,_=build(net,recipes,rank,ck,r,actions,
                                                          0 if arm=="early_only" else CAP)
        assert tuple(data.zones)==tuple(data2.zones)
        proposal_cost_delta=score2["eur"]-score["eur"]
        trials+=extra
        if e.dominates(best2,score2,best,score) and score2["eur"]<score["eur"]-e.EPS:
            best,score=best2,score2
            accepted=1
    score=a.verify(data,c,best)
    digest=hashlib.sha256()
    for comp in best[2:]:digest.update(comp.tobytes())
    return dict(score,forecast_shutdown=edits,forecast_derate=0,proposed=proposed,accepted=accepted,
                proposal_cost_delta=proposal_cost_delta,realized_moves=len(actions),trials=trials,
                actions=menu,plan=digest.hexdigest())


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
    arms=("control","early_only","early_plus")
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
    for arm,base in (("early_only","control"),("early_plus","control"),("early_plus","early_only")):
        d=rep[arm+"_vs_"+base]={}
        d["same_plan"]=sum(r[arm]["plan"]==r[base]["plan"] for r in rows)
        d["same_menu"]=sum(r[arm]["actions"]==r[base]["actions"] for r in rows)
        for k in ("eur","ens","direct_co2_t","seconds","forecast_shutdown","accepted","proposed","trials","proposal_cost_delta"):
            x=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),total=float(x.sum()),
                      lower=int((x< -1.e-6).sum()),higher=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()