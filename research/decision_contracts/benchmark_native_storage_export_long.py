"""Long-path temporal export recovery after the audited stable plan."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_continue_shutdown import validate
from .benchmark_native_decoder import T,U,SL,Q,PQ,DB
from .benchmark_native_nuclear_thermal_tree import apply_tree
from .benchmark_native_prior_hour_bridge_safe import policy
from .benchmark_native_reinvest_service import base_plan,extend
from .benchmark_native_storage_export import shift_export
from .benchmark_native_storage_export_reverse import reverse_export
from .benchmark_native_topology_cache import PathCache


def step(c,q,paths):
    rr,ix=paths
    root=int(c.topology[-1,0])
    x,f,m,g,n=shift_export(q[2],q[4],q[5],c.st,c.costs,rr,ix,root)
    x,f,m,h,_,k=reverse_export(x,f,m,c.st,c.costs,rr,ix,root,False)
    return (q[0]-g-h,q[1],x,q[3],f,m),n+k


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        memo=PathCache()
        data,c,q=base_plan(net,recipes,rank,ck,r,memo)
        q=extend(c,q,14,memo)
        t,_,_=apply_tree(c,q,False)
        q,_,_=policy(c,q,memo(c,14),memo(c,4),"bridge",t)
        paths={depth:memo(c,depth) for depth in (8,14)}
        m=d.build_uc_model(data)
        row=dict(r,control=validate(data,c,q,m,0.))
        times={a:[] for a in paths}; out={}
        for rep in range(5):
            for depth in ((8,14) if (i+rep)%2==0 else (14,8)):
                t0=perf_counter();out[depth]=step(c,q,paths[depth]);times[depth].append(perf_counter()-t0)
        for depth,(w,n) in out.items():
            assert np.array_equal(w[2][[T,U,SL,DB]],q[2][[T,U,SL,DB]])
            assert np.allclose(w[2][[Q,PQ],:,-1],q[2][[Q,PQ],:,-1],atol=1e-8,rtol=0.)
            assert np.array_equal(w[5][0],q[5][0])
            assert np.all(w[5][1]>=q[5][1]-1e-8)
            row[f"d{depth}"]=dict(validate(data,c,w,m,float(np.median(times[depth][1:]))),moves=int(n))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(a,row[f"d{a}"]["moves"],round(row[f"d{a}"]["eur"]-row["control"]["eur"])) for a in out],flush=True)
    summ=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("control","d8","d14")))
    for a,b in (("d8","control"),("d14","control"),("d14","d8")):
        m=summ[a+"__"+b]={}
        for k in ("eur","eur_excl_ens","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            v=np.array([r[a][k]-r[b][k] for r in rows])
            m[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1e-6).sum()),higher=int((v>1e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)


if __name__=="__main__":
    main()
