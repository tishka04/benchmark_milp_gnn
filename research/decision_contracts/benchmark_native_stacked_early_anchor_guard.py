"""Test upstream root commitments paid by verified fossil savings before downstream flexibility."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from .benchmark_native_stacked_final_gate import a,prefixes,finish
from .benchmark_native_stacked_reinvest import reinvest
from .benchmark_native_decoder import SL

def dominates(candidate, cm, incumbent, im):
    return (cm["eur"] <= im["eur"] + 1.e-6
            and cm["direct_co2_t"] <= im["direct_co2_t"] + 1.e-6
            and np.all(candidate[2][SL] <= incumbent[2][SL] + 1.e-8))


def hybrid(net,recipes,rank,ck,r,arm):
    data,c,memo,p,q=prefixes(net,recipes,rank,ck,r,"stacked")
    baseline=finish(c,p,memo)
    bm=a.verify(data,c,baseline)
    if q is p:
        return dict(bm,extra_tail=0,accepted=0)
    stacked=finish(c,q,memo)
    sm=a.verify(data,c,stacked)
    if dominates(stacked,sm,baseline,bm):
        best,best_m=stacked,sm
    else:
        best,best_m=baseline,bm
    if arm=="control":
        return dict(best_m,extra_tail=0,accepted=0)
    proposed,added,_=reinvest(c,p,q,.5)
    if added<=1.e-8:
        return dict(best_m,extra_tail=0,accepted=0)
    trial=finish(c,proposed,memo)
    tm=a.verify(data,c,trial)
    if dominates(trial,tm,best,best_m) and tm["eur"]<best_m["eur"]-1.e-6:
        return dict(tm,extra_tail=1,accepted=1)
    return dict(best_m,extra_tail=1,accepted=0)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--repeats",type=int,default=2)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    records=json.loads(opt.cohort.read_bytes())["test"]
    ids=[r["scenario_id"] for r in records]
    assert len(set(ids))==len(ids)==24
    conf=dict(ids=ids,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              repeats=opt.repeats,description="both arms retain the best guarded final plan; challenger can audit a third tail only when pre-tail root shift adds export; timing includes the extra work")
    spec=opt.out/"protocol.json"
    if spec.exists():
        assert json.loads(spec.read_bytes())==conf
    else:
        spec.write_text(json.dumps(conf))
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=[]
    for i,item in enumerate(records):
        uid=item["scenario_id"]
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            r=dict(file=item["path"],uuid=uid,family="fresh_critical",reference_cost=None,reference_certified=False)
            row={k:r[k] for k in ("uuid","family","reference_cost","reference_certified")}
            times={k:[] for k in ("control","stacked")}
            for j in range(opt.repeats):
                order=("control","stacked") if (j+i)%2==0 else ("stacked","control")
                for arm in order:
                    t=perf_counter()
                    row[arm]=hybrid(net,recipes,rank,ck,r,arm)
                    times[arm].append(perf_counter()-t)
            for arm in times:
                row[arm]["seconds"]=median(times[arm][1:] or times[arm])
                ref=row["reference_cost"]
                row[arm]["gap_pct"]=100.*(row[arm]["eur"]-ref)/abs(ref) if ref is not None and abs(ref)>1. else None
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1,row["family"],round(row["stacked"]["eur"]-row["control"]["eur"]),flush=True)
    report={}
    for f in ["all"]+list(dict.fromkeys(r["family"] for r in rows)):
        rr=[r for r in rows if f=="all" or r["family"]==f]
        s=report[f]=dict(n=len(rr),proven=sum(r["reference_certified"] for r in rr),gaps={})
        for arm in ("control","stacked"):
            z=[r[arm]["gap_pct"] for r in rr if r[arm]["gap_pct"] is not None]
            s["gaps"][arm]=median(z) if z else None
        for k in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r["stacked"][k]-r["control"][k] for r in rr])
            s[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),total=float(z.sum()),
                      lower=int((z< -1.e-6).sum()),higher=int((z>1.e-6).sum()))
    report["extra_tail_cases"]=sum(r["stacked"]["extra_tail"] for r in rows)
    report["accepted_trials"]=sum(r["stacked"]["accepted"] for r in rows)
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
