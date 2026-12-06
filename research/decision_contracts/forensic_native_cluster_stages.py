"""Locate which scheduling stage amplifies or absorbs a grouped proposal."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import benchmark_native_nuclear_storage_credit as b
from . import benchmark_native_reinvest_service as ri
from .benchmark_native_cluster_commitment_signal import offer
from .benchmark_native_cluster_strong_guard import install,verify
from .benchmark_native_anchor_credit_uprate import apply
from .benchmark_native_topology_cache import install as path_install
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_decoder import T,U,O,N,H,SW,WW,SL


def trace(data,c,q):
    check=verify(data,q)
    x=q[2]
    totals={key:float(x[k].sum()*c.costs[0]) for key,k in
            (("fossil",T),("overgen",O),("nuclear",N),("hydro",H),("wind_spill",WW),("solar_spill",SW),("ens",SL))}
    totals["on_hours"]=float(x[U].sum())
    totals["eur"]=float(check["cost"])
    return dict(energy=totals,components=check["cost_components"])


def run(net,recipes,rank,ck,r,raw,mode):
    data,c,q,y,_=raw
    memo=b.PathCache()
    adjusted=None
    picks,merit=offer(c,q,mode) if mode!="control" else ([],0.)
    start=q
    if picks:
        adjusted=y.copy()
        for z,a,e in picks:
            adjusted[z,a:e,0]=-1.5
        start=b.d.dispatch(c,adjusted)
    row=dict(picks=picks,optimistic=merit,raw=trace(data,c,start))
    with install(raw,adjusted),path_install(memo):
        _,_,q=ri.s.plan(net,recipes,rank,ck,r,"mixed")
        row["initial_tail"]=trace(data,c,q)
        q,*_=ri.s.apply(c,q,"cover",128)
        row["cover"]=trace(data,c,q)
        snaps,_=ri.prefixes(c,q,(64,96,128))
        base=ri.tail(c,snaps[64])
        best=base
        seen={id(snaps[64])}
        for cap in (96,128):
            if id(snaps[cap]) in seen:continue
            seen.add(id(snaps[cap]))
            nxt=ri.tail(c,snaps[cap])
            if guard(c,base,nxt,True) and nxt[0]<best[0]-1.e-7: best=nxt
    row["adaptive"]=trace(data,c,best)
    extra=b.extend(c,best,14,memo)
    row["extra14"]=trace(data,c,extra)
    cut,_,_=b.apply_tree(c,extra,False)
    row["nuclear_tree"]=trace(data,c,cut)
    final,_,_=b.policy(c,extra,memo(c,14),memo(c,4),"bridge",cut)
    row["safe_bridge"]=trace(data,c,final)
    w,_,_=apply(c,final,"either")
    row["carbon"]=trace(data,c,w)
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","eval","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    test=json.loads(opt.cohort.read_bytes())["test"]
    source=[]
    for r in test:
        ref=json.loads((opt.eval/(r["scenario_id"]+".json")).read_bytes())
        if ref["cluster"]["keep"]:
            source.append((ref["cluster"]["eur"]-ref["control"]["eur"],r,ref))
    out=[]
    for _,r,ref in sorted(source,key=lambda item:item[0])[:4]:
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            raw=b.d.base(net,r)
            arms={m:run(net,recipes,rank,ck,r,raw,m) for m in ("control","single","cluster")}
            for m in arms:
                assert np.isclose(arms[m]["safe_bridge"]["energy"]["eur"],ref[m]["eur"],rtol=1.e-10,atol=1.e-5),(m,r)
            stages=("raw","initial_tail","cover","adaptive","extra14","nuclear_tree","safe_bridge","carbon")
            d={}
            for s in stages:
                a,z=arms["cluster"][s],arms["control"][s]
                d[s]=dict(energy={k:a["energy"][k]-z["energy"][k] for k in z["energy"]},
                          components={k:a["components"][k]-z["components"][k] for k in z["components"]})
            row=dict(r,arms=arms,delta=d)
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        out.append(row)
        print(r["scenario_id"],[(m,round(v["energy"]["eur"])) for m,v in row["delta"].items()],flush=True)
    (opt.out/"summary.json").write_text(json.dumps([{"scenario_id":r["scenario_id"],"delta":r["delta"]} for r in out],indent=2))


if __name__=="__main__":
    main()