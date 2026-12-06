"""Pilot a paired off-window and standby donor start after storage balancing."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch

from .benchmark_native_joint_donor_storage import a,prefixes,finish,dominates,cover,install,menu,trial,EPS,CAP


def refine(c,memo,prefix,cap=CAP):
    with install(memo):
        actions=menu(c,prefix)
        rd,rb=cover.prepare(c,14),cover.prepare(c,8)
    best=prefix
    for act in actions[:cap]:
        cand,*_=trial(c,prefix,act,rd,rb,False)
        if cand[0]<best[0]-EPS:
            best=cand
    return best,min(len(actions),cap)


def execute(net,recipes,rank,ck,r,arm):
    data,c,memo,p,q=prefixes(net,recipes,rank,ck,r,"stacked")
    baseline=finish(c,p,memo)
    bm=a.verify(data,c,baseline)
    trials=0
    if arm=="merged":
        # Replace the second finished branch only; keep p as fallback.
        # This is not a guard against the unevaluated original q.
        q,trials=refine(c,memo,q)
    chosen,pref,score=baseline,p,bm
    if q is not p:
        candidate=finish(c,q,memo)
        cm=a.verify(data,c,candidate)
        if dominates(candidate,cm,baseline,bm):
            chosen,pref,score=candidate,q,cm
    if arm=="extra":
        w,trials=refine(c,memo,pref)
        if w is not pref:
            candidate=finish(c,w,memo)
            cm=a.verify(data,c,candidate)
            if dominates(candidate,cm,chosen,score) and cm["eur"]<score["eur"]-EPS:
                chosen,score=candidate,cm
    # Return the hourly ENS array for offline comparison to old q. Do not
    # assert merged strictly dominates the strongest: its fallback is only p.
    from .benchmark_native_decoder import SL
    return dict(score,trials=trials,proposed=0,accepted=int(chosen is not baseline),
                hourly_ens=chosen[2][SL].tolist())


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
    arms=("strong","extra","merged")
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
                j=(i+h)%3
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter()
                    row[arm]=execute(net,recipes,rank,ck,r,arm)
                    times[arm].append(perf_counter()-t)
            a0=np.asarray(row["strong"].pop("hourly_ens"))
            for arm in arms[1:]:
                row[arm]["increased_service_cells"]=int(np.count_nonzero(np.asarray(row[arm].pop("hourly_ens"))>a0+1.e-8))
            for arm in arms:row[arm]["seconds"]=median(times[arm][1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(arm,round(row[arm]["eur"]-row["strong"]["eur"]),row[arm]["proposed"],row[arm]["accepted"]) for arm in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("merged","extra"),("merged","strong"),("extra","strong")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            x=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),total=float(x.sum()),
                      lower=int((x< -1.e-6).sum()),higher=int((x>1.e-6).sum()))
    rep["stats"]={arm:{k:sum(r[arm][k] for r in rows) for k in ("trials","accepted")} for arm in arms}
    rep["service_regressions"]={arm:sum(r[arm]["increased_service_cells"]>0 for r in rows) for arm in arms[1:]}
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()