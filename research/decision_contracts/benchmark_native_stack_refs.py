"""Replay stacked physical corrections against unchanged offline HiGHS references."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_continue_shutdown import validate
from .benchmark_native_nuclear_thermal_tree import apply_tree
from .benchmark_native_prior_hour_bridge_safe import policy
from .benchmark_native_reinvest_service import base_plan,extend
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_topology_cache import PathCache
from .summarize_native_frozen_refs import summarize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","eval","refs","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    arms=("extended","extra14","tree","safe_bridge")
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        sid=r["scenario_id"]
        dst=opt.out/(sid+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        memo=PathCache()
        data,c,base=base_plan(net,recipes,rank,ck,r,memo)
        extra=extend(c,base,14,memo)
        tree,_,_=apply_tree(c,extra,False)
        final,_,_=policy(c,extra,memo(c,14),memo(c,4),"bridge",tree)
        assert guard(c,base,final,True)
        known=json.loads((opt.eval/(sid+".json")).read_bytes())
        assert known["scenario_id"]==sid and known["path"]==r["path"]
        model=d.build_uc_model(data)
        row=dict(r)
        for arm,w in zip(arms,(base,extra,tree,final),strict=True):
            row[arm]=validate(data,c,w,model,0.)
            if arm in ("extended","extra14"):
                for k in ("eur","ens","direct_co2_t","gross_imports","gross_exports"):
                    assert np.isclose(row[arm][k],known[arm][k],rtol=1e-10,atol=1e-6),(sid,arm,k)
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,round(final[0]-base[0]),round(final[1]-base[1],2),flush=True)
    path=opt.out/"evaluation_rows.json";path.write_text(json.dumps(dict(rows=rows),indent=2))
    report=summarize(path,opt.refs,arms)
    assert report["n"]==report["references"]==report["incumbents"]
    refs=[json.loads((opt.refs/(r["scenario_id"]+".json")).read_bytes()) for r in rows]
    for arm in arms:
        report["arms"][arm]["median_eur_excl_ens_vs_incumbent"]=float(median(
            r[arm]["eur_excl_ens"]-h["eur"]+h["components"]["ens"] for r,h in zip(rows,refs,strict=True)))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
