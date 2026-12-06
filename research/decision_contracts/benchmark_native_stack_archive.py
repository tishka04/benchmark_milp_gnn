"""Compare the evolved frozen stack on a preselected subset of the six-family archive."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_decoder import as_plan
from .benchmark_native_nuclear_thermal_tree import apply_tree
from .benchmark_native_prior_hour_bridge_safe import policy
from .benchmark_native_reinvest_service import base_plan,extend
from .benchmark_native_topology_cache import PathCache
from research.three_papers.core import FAMILIES,sha
from src.operational_exit.physics import PHYSICS,validate_dispatch


def execute(net,recipes,rank,ck,r):
    memo=PathCache()
    case=dict(path=r["file"],scenario_id=r["uuid"])
    data,c,q=base_plan(net,recipes,rank,ck,case,memo)
    q=extend(c,q,14,memo)
    t,_,_=apply_tree(c,q,False)
    final,_,_=policy(c,q,memo(c,14),memo(c,4),"bridge",t)
    return data,c,final


def verify(data,c,q):
    disp=dict(physics=PHYSICS,zones=data.zones,periods=data.periods,lines=list(data.lines),
              values={k:v.tolist() for k,v in as_plan(q).items()})
    audit=validate_dispatch(data,disp)
    assert audit["valid"],audit
    assert np.isclose(q[0],audit["cost"],rtol=1e-10,atol=1e-3)
    return d.metrics(c,q,0.)


def main():
    parser=ArgumentParser(description=__doc__)
    for a in ("archive","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    parser.add_argument("--per-family",type=int,default=12)
    opts=parser.parse_args()
    opts.out.mkdir(exist_ok=True,parents=True)
    source=[]
    for f in opts.archive.glob("*.json"):
        x=json.loads(f.read_bytes())
        if "uuid" in x and x["fixed_graph"].get("success"):
            source.append(x)
    assert len(source)==600
    groups={family:sorted((r for r in source if r["family"]==family),
                 key=lambda r:hashlib.sha256(("stack-audit-v1|"+r["uuid"]).encode()).hexdigest()
                 )[:opts.per_family] for family in FAMILIES}
    queue=[groups[family][j] for j in range(opts.per_family) for family in FAMILIES]
    protocol=dict(checkpoint_sha256=sha(opts.checkpoint),method="stack through safe bridge",subset="sha256(stack-audit-v1|uuid)",
                  per_family=opts.per_family,ids=[r["uuid"] for r in queue])
    p=opts.out/"protocol.json"
    if p.exists():
        assert json.loads(p.read_bytes())==protocol
    else:
        p.write_text(json.dumps(protocol,indent=2))
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opts.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,r in enumerate(queue):
        dst=opts.out/(r["uuid"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        assert sha(Path(r["file"]))==r["scenario_sha256"] and r["dt_hours"]==1
        sec=[]
        try:
            for _ in range(3):
                start=perf_counter()
                data,c,q=execute(net,recipes,rank,ck,r)
                m=verify(data,c,q)
                sec.append(perf_counter()-start)
            m["seconds"]=median(sec[1:])
            m["cost"]=m["eur"];m["co2"]=m["direct_co2_t"]
            m["success"]=True
            ref=r["reference_cost"]
            m["cost_gap_pct"]=100.*(m["cost"]-ref)/abs(ref) if ref is not None and abs(ref)>1. else None
        except (ValueError,AssertionError) as err:
            m=dict(success=False,error=repr(err),cost_gap_pct=None)
        row=dict(r,stack=m)
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,r["family"],round(m["cost_gap_pct"] or 0.,2),flush=True)
    report={}
    for fam,src in groups.items():
        cohort=[r for r in rows if r["family"]==fam]
        group=dict(n=len(cohort),proven=sum(r["reference_certified"] for r in cohort),returned=sum(r["stack"]["success"] for r in cohort))
        for a in ("fixed_graph","highs","rh","jepa","pipeline"):
            match=[r for r in cohort if r[a].get("success") and r["stack"]["success"]]
            z=group[a]=dict(paired=len(match))
            for k in ("cost","cost_gap_pct","ens","co2","seconds"):
                v=[r["stack"][k]-r[a][k] for r in match if r["stack"][k] is not None and r[a].get(k) is not None]
                z[k]=median(v) if v else None
        v=[r["stack"]["cost_gap_pct"] for r in cohort if r["stack"]["cost_gap_pct"] is not None]
        group["stack_gap_pct"]=median(v) if v else None
        report[fam]=group
    (opts.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
