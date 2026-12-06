"""Independent native replay of the double-audited fallback."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from .benchmark_native_stacked_final_gate import a,hybrid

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
              repeats=opt.repeats,description="whole audited hybrid, refreshed8 vs audited final fallback with same shared prefix where possible; actual budgets differ")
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
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
