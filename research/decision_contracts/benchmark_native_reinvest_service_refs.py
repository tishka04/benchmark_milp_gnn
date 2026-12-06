"""Replay the additional long service routes against existing offline HiGHS certificates."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_reinvest_service import base_plan,extend
from .benchmark_native_topology_cache import PathCache
from .benchmark_native_decoder import as_plan
from .benchmark_low_transfer import evaluate
from .summarize_native_frozen_refs import summarize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","eval","refs","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        sid=r["scenario_id"]
        dst=opt.out/(sid+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        memo=PathCache()
        data,c,base=base_plan(net,recipes,rank,ck,r,memo)
        new=extend(c,base,14,memo)
        old=json.loads((opt.eval/(sid+".json")).read_bytes())
        assert old["path"]==r["path"] and old["scenario_id"]==sid
        m=d.build_uc_model(data)
        expected=old["extended"]
        assert np.isclose(base[0],expected["eur"],rtol=1.e-10,atol=1.e-4)
        assert np.isclose(base[1],expected["ens"],rtol=1.e-10,atol=1.e-6)
        rec=dict(r)
        audit=None
        for arm,w in (("extended",base),("extra14",new)):
            if w is not base or audit is None:
                audit=evaluate(data,as_plan(w),model=m)
                assert not audit["infeasibilities"] and np.isclose(audit["objective"],w[0],rtol=1.e-10,atol=1.e-4)
            rec[arm]=dict(d.metrics(c,w,0.),audit=audit["max_violation"])
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,round(rec["extra14"]["ens"]-rec["extended"]["ens"],2),flush=True)
    ev=opt.out/"evaluation_rows.json"
    ev.write_text(json.dumps(dict(rows=rows),indent=2))
    names=("extended","extra14")
    report=summarize(ev,opt.refs,names)
    assert report["n"]==report["references"]==report["incumbents"]
    refs=[json.loads((opt.refs/(r["scenario_id"]+".json")).read_bytes()) for r in rows]
    for arm in names:
        report["arms"][arm]["median_eur_excl_ens_vs_incumbent"]=float(median(
            r[arm]["eur_excl_ens"]-h["eur"]+h["components"]["ens"] for r,h in zip(rows,refs,strict=True)))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()

