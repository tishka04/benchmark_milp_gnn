"""Measure the frozen carbon swap against unchanged archived MILP incumbents."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_anchor_tree_credit import apply
from .summarize_native_frozen_refs import summarize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","eval","refs","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    arms=("safe_bridge","credit_only","swap")
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        sid=r["scenario_id"]
        dst=opt.out/(sid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            memo=b.PathCache()
            data,c,q=b.base_plan(net,recipes,rank,ck,r,memo)
            q=b.extend(c,q,14,memo)
            t,_,_=b.apply_tree(c,q,False)
            q,_,_=b.policy(c,q,memo(c,14),memo(c,4),"bridge",t)
            model=b.d.build_uc_model(data)
            row=dict(r,safe_bridge=b.validate(data,c,q,model,0.))
            known=json.loads((opt.eval/(sid+".json")).read_bytes())
            assert known["scenario_id"]==sid and known["path"]==r["path"]
            for k in ("eur","ens","direct_co2_t","gross_imports","gross_exports"):
                assert np.isclose(row["safe_bridge"][k],known["safe_bridge"][k],rtol=1.e-10,atol=1.e-6)
            for m,mode in (("credit_only",0),("swap",1)):
                w,credit,n=apply(c,q,mode)
                row[m]=dict(b.validate(data,c,w,model,0.),credit=credit,new_on_hours=n)
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,rows[-1]["swap"]["new_on_hours"],round(rows[-1]["swap"]["eur"]-rows[-1]["safe_bridge"]["eur"]),flush=True)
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