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

from .benchmark_native_learning_ablation import ARMS,ranked

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("archive","full_cycle","reuse","checkpoint","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    ids=json.loads((opt.archive/"protocol.json").read_bytes())["ids"]
    assert len(set(ids))==len(ids)==600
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
            reused=opt.reuse/(uid+".json")
            cycle=json.loads((opt.full_cycle/(uid+".json")).read_bytes())["both"]
            if reused.exists():
                row=json.loads(reused.read_bytes())
                assert np.isclose(row["both"]["eur"],cycle["eur"],rtol=1.e-10,atol=.001)
            else:
                row={k:src[k] for k in ("uuid","family","reference_cost","reference_certified")}
                row["both"]=cycle
                for m in arms[1:]:
                    with ranked(m):
                        row[m]=trial(net,recipes,rank,ck,src,"both")
                for m in arms:
                    r=row[m];ref=row["reference_cost"]
                    r["gap_pct"]=100.*(r["eur"]-ref)/abs(ref) if ref is not None and abs(ref)>1. else None
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        if (i+1)%24==0:print(i+1,flush=True)
    report={}
    for f in ["all"]+list(dict.fromkeys(r["family"] for r in rows)):
        rr=[r for r in rows if f=="all" or r["family"]==f]
        out=dict(n=len(rr), gaps={m:median([r[m]["gap_pct"] for r in rr if r[m]["gap_pct"] is not None]) for m in arms})
        for m,m0 in (("both","physical"),("first_only","physical"),("second_only","physical"),
                     ("both","first_only"),("both","second_only")):
            z={}
            for k in ("eur","ens","direct_co2_t"):
                v=np.array([r[m][k]-r[m0][k] for r in rr])
                z[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                           lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
            out[m+"__"+m0]=z
        report[f]=out
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report["all"],flush=True)

if __name__=="__main__":
    main()
