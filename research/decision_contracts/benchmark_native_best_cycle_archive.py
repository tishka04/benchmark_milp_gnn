"""Replay both screened storage corrections against current archival results."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_best_archive as a
from .benchmark_native_cancel_clean_screen import cancel_clean
from .benchmark_native_cancel_clean_reverse_screen import reverse_clean
from .benchmark_native_topology_cache import PathCache
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_decoder import Q,PQ
from research.three_papers.core import sha

def trial(net,recipes,rank,ck,r,arm):
    data,c,q=a.execute(net,recipes,rank,ck,r)
    if arm!="old":
        paths=PathCache()(c,8)
        x,f,g,_,_=cancel_clean(q[2],q[4],c.st,c.costs,*paths,True)
        if arm=="both":
            x,f,h,_=reverse_clean(x,f,c.st,c.costs,*paths,True)
            g+=h
        w=(q[0]-g,q[1],x,q[3],f,q[5])
        assert guard(c,q,w,True)
        assert np.allclose(x[[Q,PQ],:,-1],q[2][[Q,PQ],:,-1],atol=1.e-8,rtol=0.)
    else:
        w=q
    return a.verify(data,c,w)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("archive","selection","checkpoint","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    ids=json.loads((opt.selection/"protocol.json").read_bytes())["ids"]
    assert len(set(ids))==len(ids)==72
    code=sha(Path(__file__));cksha=sha(opt.checkpoint)
    data0=dict(ids=ids,code_sha256=code,checkpoint_sha256=cksha,preparation="new 8-link path cache included")
    spec=opt.out/"protocol.json"
    if spec.exists():
        assert json.loads(spec.read_bytes())==data0
    else:
        spec.write_text(json.dumps(data0))
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    arms=("old","forward","both")
    rows=[]
    for i,uid in enumerate(ids):
        src=json.loads((opt.archive/(uid+".json")).read_bytes())
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            assert sha(Path(src["file"]))==src["scenario_sha256"]
            row={k:src[k] for k in ("uuid","family","reference_cost","reference_certified","reference_bound")}
            times={m:[] for m in arms}
            for rep in range(4):
                order=arms[(i+rep)%3:]+arms[:(i+rep)%3]
                for m in order:
                    t=perf_counter()
                    row[m]=trial(net,recipes,rank,ck,src,m)
                    times[m].append(perf_counter()-t)
            assert np.isclose(src["stack"]["cost"],row["old"]["eur"],rtol=1.e-10,atol=.001)
            for m in arms:
                row[m]["seconds"]=median(times[m][1:])
                ref=row["reference_cost"]
                assert ref is not None
                row[m]["gap_pct"]=100.*(row[m]["eur"]-ref)/abs(ref) if abs(ref)>1. else None
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,src["family"],[round(row[m]["eur"]-row["old"]["eur"]) for m in arms],flush=True)
    report={}
    for f in list(dict.fromkeys(r["family"] for r in rows)):
        rr=[r for r in rows if r["family"]==f]
        out=dict(n=len(rr),proven=sum(r["reference_certified"] for r in rr),
                 gaps={m:median([r[m]["gap_pct"] for r in rr if r[m]["gap_pct"] is not None]) for m in arms})
        for m,m0 in (("forward","old"),("both","old"),("both","forward")):
            z={}
            for k in ("eur","ens","direct_co2_t","seconds","cycle_mwh"):
                v=np.array([r[m][k]-r[m0][k] for r in rr])
                z[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                           lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
            out[m+"__"+m0]=z
        report[f]=out
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
