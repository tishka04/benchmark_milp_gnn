"""Spend measured fossil savings on export only as an explicit Pareto trade-off."""
import argparse
import logging
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch

from .benchmark_native_stacked_final_gate import a,prefixes,finish
from .benchmark_native_anchor_carbon_swap import root_trial
from .benchmark_native_anchor_credit_uprate import uprate
from .benchmark_native_decoder import T,SL

ARMS={"retain":0.,"quarter":.25,"half":.5}

def make_base(net,recipes,rank,ck,r):
    data,c,memo,p,q=prefixes(net,recipes,rank,ck,r,"stacked")
    old=finish(c,p,memo)
    cm=a.d.metrics(c,old,0.)
    new=old if q is p else finish(c,q,memo)
    nm=a.d.metrics(c,new,0.)
    if (nm["eur"]<=cm["eur"]+1.e-6 and
        nm["direct_co2_t"]<=cm["direct_co2_t"]+1.e-6 and
        np.all(new[2][SL]<=old[2][SL]+1.e-8)):
        return data,c,old,new
    return data,c,old,old

def reinvest(c,control,z,fraction):
    # All thermal facilities in each native case share a direct factor.
    # This never spends an unused forecast or a solver/reference label.
    budget=fraction*max(0.,control[2][T].sum()-z[2][T].sum())
    if budget<=1.e-8:
        return z,0.,0
    root=int(c.topology[-1,0])
    x,m,g,added=uprate(z[2],z[5],c.st,c.costs,root,budget)
    y,n,h,length=root_trial(z[2],z[5],c.st,c.costs,root,budget,False)
    length_used=0
    if h>g:
        x,m,g=y,n,h
        added=float(x[T,root].sum()-z[2][T,root].sum())
        length_used=length
    assert added<=budget+1.e-6
    return (z[0]-g,z[1],x,z[3],z[4],m),added*c.costs[0],length_used

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,old,plan=make_base(net,recipes,rank,ck,dict(file=r["path"],uuid=r["scenario_id"]))
            reference=a.verify(data,c,old)
            row={};seconds={k:[] for k in ARMS}
            for h in range(5):
                keys=list(ARMS);off=(i+h)%len(keys)
                for k in keys[off:]+keys[:off]:
                    t=perf_counter()
                    z,mwh,starts=reinvest(c,old,plan,ARMS[k])
                    seconds[k].append(perf_counter()-t)
                    if h==0:
                        assert np.array_equal(old[2][SL],z[2][SL])
                        rec=a.verify(data,c,z)
                        assert rec["eur"]<=reference["eur"]+1.e-6
                        assert rec["direct_co2_t"]<=reference["direct_co2_t"]+1.e-6
                        row[k]=dict(rec,added_mwh=mwh,started_hours=starts)
            for k in ARMS:
                row[k]["seconds"]=median(seconds[k][1:])
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["retain"]["eur"]),round(row[k]["added_mwh"])) for k in ARMS],flush=True)
    rep=dict(n=len(rows))
    for k in ("quarter","half"):
        rep[k]={}
        for m in ("eur","ens","direct_co2_t","seconds","added_mwh"):
            delta=np.array([r[k][m]-r["retain"][m] for r in rows])
            rep[k][m]=dict(med=float(np.median(delta)),p90=float(np.quantile(delta,.9)),total=float(sum(delta)),
                           lower=int(sum(delta< -1.e-6)),higher=int(sum(delta>1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()