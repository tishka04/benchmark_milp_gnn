"""Matched archive replay of the newer shutdown transactions through the entire audited hybrid."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_best_archive as a
from . import benchmark_native_shutdown_cover as cover
from .benchmark_native_shutdown_bridge_reach import run as bridge
from .benchmark_native_best_cycle_archive import cancel_clean,reverse_clean
from .benchmark_native_cache_reinvest import tail
from .benchmark_native_topology_cache import PathCache,install
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_decoder import Q,PQ
from .benchmark_native_shutdown_combined_cut import continuation
from .benchmark_native_shutdown_online_backup import run as with_backup
from .benchmark_native_shutdown_ramp_programmed import programmed
from . import benchmark_native_shutdown_ramp_spare as ramp


def stages(net,recipes,rank,ck,r,arm):
    stats={}
    memo=PathCache()
    case=dict(path=r["file"],scenario_id=r["uuid"])
    if arm=="unused_original":
        data,c,q=a.base_plan(net,recipes,rank,ck,case,memo)
    else:
        with install(memo):
            data,c,q=cover.plan(net,recipes,rank,ck,case,"mixed")
            q,*_=cover.apply(c,q,"cover",128)
            first,_=bridge(c,q,4,64)
            revised,_=bridge(c,first,8,64)
            if arm=="stacked":
                revised,_=with_backup(c,revised,True,16)
                revised,_=continuation(c,revised,True,16)
                old=ramp.new_menu
                try:
                    ramp.new_menu=programmed
                    revised,_=ramp.next_stage(c,revised,True,16)
                finally:
                    ramp.new_menu=old
            early=tail(c,first)
            nxt=tail(c,revised)
            q=nxt if guard(c,early,nxt,True) and nxt[0]<early[0]-1.e-7 else early
    stats["shutdown_tail"]=a.d.metrics(c,q,0.)
    q=a.extend(c,q,14,memo)
    stats["extend14"]=a.d.metrics(c,q,0.)
    t,_,_=a.apply_tree(c,q,False)
    stats["tree"]=a.d.metrics(c,t,0.)
    final,_,_=a.policy(c,q,memo(c,14),memo(c,4),"bridge",t)
    stats["policy"]=a.d.metrics(c,final,0.)
    final=a.apply(c,final,"either")[0]
    stats["either"]=a.d.metrics(c,final,0.)
    paths=PathCache()(c,8)
    x,f,g,_,_=cancel_clean(final[2],final[4],c.st,c.costs,*paths,True)
    x,f,h,_=reverse_clean(x,f,c.st,c.costs,*paths,True)
    w=(final[0]-g-h,final[1],x,final[3],f,final[5])
    assert guard(c,final,w,True)
    assert np.allclose(x[[Q,PQ],:,-1],final[2][[Q,PQ],:,-1],atol=1.e-8,rtol=0.)
    stats["final"]=a.verify(data,c,w)
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","census","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    ids=json.loads((opt.census/"protocol.json").read_bytes())["ids"]
    rows=[]
    for uid in ids:
        after=json.loads((opt.census/(uid+".json")).read_bytes())
        measures=("eur","direct_co2_t")
        if not any(after["refreshed8"][k]>after["old"][k]+1.e-6 for k in measures):
            continue
        r=json.loads((opt.archive/(uid+".json")).read_bytes())
        if hashlib.sha256(Path(r["file"]).read_bytes()).hexdigest()!=r["scenario_sha256"]:
            raise ValueError(f"mismatched archived case {uid}")
        old,new=(stages(net,recipes,rank,ck,r,arm) for arm in ("control","stacked"))
        delta={}
        for k in old:
            delta[k]={m:new[k][m]-old[k][m] for m in ("eur","ens","direct_co2_t")}
        for m in ("eur","ens","direct_co2_t"):
            expected=after["refreshed8"][m]-after["old"][m]
            assert abs(expected-delta["final"][m])<1.e-3,(uid,m)
        row=dict(uid=uid, family=r["family"],delta=delta)
        rows.append(row)
        print(len(rows),row,flush=True)
    dq={}
    for m in ("eur","direct_co2_t"):
        rr=[r for r in rows if r["delta"]["final"][m]>1.e-6]
        dq[m]=dict(regressions=len(rr),first_negative={},
                   max_final=max(r["delta"]["final"][m] for r in rr))
        for r in rr:
            k=next(k for k in r["delta"] if r["delta"][k][m]>1.e-6)
            dq[m]["first_negative"][k]=dq[m]["first_negative"].get(k,0)+1
        dq[m]["paired_medians"]={k:float(np.median([r["delta"][k][m] for r in rr])) for k in rr[0]["delta"]}
    (opt.out/"rows.json").write_text(json.dumps(rows,indent=2))
    (opt.out/"summary.json").write_text(json.dumps(dq,indent=2))
    print(dq,flush=True)

if __name__=="__main__":
    main()