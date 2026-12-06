"""Repeat the final eight-link battery correction over all 600 archive cases."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from . import benchmark_native_best_archive as a
from .benchmark_native_best_cycle_archive import trial
from research.three_papers.core import sha

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("archive","subset","checkpoint","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    spec=json.loads((opt.archive/"protocol.json").read_bytes())
    ids=spec["ids"]
    assert len(set(ids))==len(ids)==600 and sha(opt.checkpoint)==spec["checkpoint_sha256"]
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,uid in enumerate(ids):
        src=json.loads((opt.archive/(uid+".json")).read_bytes())
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            assert sha(Path(src["file"]))==src["scenario_sha256"]
            reused=opt.subset/(uid+".json")
            if reused.exists():
                row=json.loads(reused.read_bytes())
                assert np.isclose(row["old"]["eur"],src["stack"]["cost"],rtol=1.e-10,atol=.001)
            else:
                plan=trial(net,recipes,rank,ck,src,"both")
                ref=src["reference_cost"]
                assert ref is not None
                plan["gap_pct"]=100.*(plan["eur"]-ref)/abs(ref) if abs(ref)>1. else None
                row={k:src[k] for k in ("uuid","family","reference_cost","reference_certified","reference_bound")}
                row["old"]={k:src["stack"][k] for k in ("eur","ens","direct_co2_t","cycle_mwh")}
                row["old"]["gap_pct"]=src["stack"]["cost_gap_pct"]
                row["both"]=plan
            assert row["both"]["eur"]<=row["old"]["eur"]+.001
            assert row["both"]["ens"]<=row["old"]["ens"]+.001
            assert row["both"]["direct_co2_t"]<=row["old"]["direct_co2_t"]+.001
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        if (i+1)%24==0:
            print(i+1,flush=True)
    report={}
    for f in list(dict.fromkeys(r["family"] for r in rows)):
        rr=[r for r in rows if r["family"]==f]
        assert len(rr)==100
        out=dict(n=len(rr),proven=sum(r["reference_certified"] for r in rr),
                 near_zero_ens=sum(r["both"]["ens"]<.001 for r in rr),
                 gaps={m:median([r[m]["gap_pct"] for r in rr if r[m]["gap_pct"] is not None]) for m in ("old","both")})
        for k in ("eur","ens","direct_co2_t","cycle_mwh"):
            v=np.array([r["both"][k]-r["old"][k] for r in rr])
            out[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                        lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
        report[f]=out
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
