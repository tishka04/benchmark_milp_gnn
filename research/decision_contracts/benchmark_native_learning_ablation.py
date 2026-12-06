"""Factorial ablation of both learned rankers in the current audited hybrid."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation as a
from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_best_archive as archive
from .benchmark_native_best_cycle_archive import trial

ARMS={"both":(True,True),"first_only":(True,False),"second_only":(False,True),"physical":(False,False)}

@contextmanager
def ranked(arm):
    first,second=ARMS[arm]
    base_rank=a.run_rank
    local_select=d.select
    def initial(c,model,method,*args,**kwargs):
        return base_rank(c,model,"rule_point" if not first and method=="net_point" else method,*args,**kwargs)
    def later(which,*args,**kwargs):
        return local_select("batched" if not second and which=="batched_learned" else which,*args,**kwargs)
    a.run_rank=initial
    d.select=later
    try:yield
    finally:
        a.run_rank=base_rank
        d.select=local_select

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("archive","subset","checkpoint","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    ids=json.loads((opt.subset/"protocol.json").read_bytes())["ids"]
    assert len(set(ids))==len(ids)==72
    torch.set_num_threads(1)
    net,recipes=archive.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=archive.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    arms=tuple(ARMS)
    rows=[]
    for i,uid in enumerate(ids):
        src=json.loads((opt.archive/(uid+".json")).read_bytes())
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={k:src[k] for k in ("uuid","family","reference_cost","reference_certified")}
            times={m:[] for m in arms}
            for rep in range(3):
                order=arms[(i+rep)%4:]+arms[:(i+rep)%4]
                for m in order:
                    t=perf_counter()
                    with ranked(m):
                        row[m]=trial(net,recipes,rank,ck,src,"both")
                    times[m].append(perf_counter()-t)
            ref=json.loads((opt.subset/(uid+".json")).read_bytes())["both"]
            for k in ("eur","ens","direct_co2_t"):
                assert np.isclose(row["both"][k],ref[k],rtol=1.e-10,atol=.001)
            for m in arms:
                r=row[m];r["seconds"]=median(times[m][1:])
                ref=row["reference_cost"]
                r["gap_pct"]=100.*(r["eur"]-ref)/abs(ref) if ref is not None and abs(ref)>1. else None
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,src["family"],[int(round(row[m]["eur"]-row["physical"]["eur"])) for m in arms],flush=True)
    report={}
    for f in ["all"]+list(dict.fromkeys(r["family"] for r in rows)):
        rr=[r for r in rows if f=="all" or r["family"]==f]
        out=dict(n=len(rr), gaps={m:median([r[m]["gap_pct"] for r in rr if r[m]["gap_pct"] is not None]) for m in arms})
        for m,m0 in (("both","physical"),("first_only","physical"),("second_only","physical"),
                     ("both","first_only"),("both","second_only")):
            z={}
            for k in ("eur","ens","direct_co2_t","seconds"):
                v=np.array([r[m][k]-r[m0][k] for r in rr])
                z[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                           lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
            out[m+"__"+m0]=z
        report[f]=out
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report["all"],flush=True)

if __name__=="__main__":
    main()
