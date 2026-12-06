"""Paired native development rollout: no teacher in the one-pass student."""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_trajectory_student_traces as trace
from .benchmark_native_trajectory_student import Student, proposal
from .trajectory_tree_flow_diagnostic import decoded_pressure
from .benchmark_native_decoder import T,U,C,B,P,PD,Q,PQ,SL,TC,BP,PP
ec,tr,m,e=trace.ec,trace.tr,trace.m,trace.e
ARMS=("base","teacher","physical","student","programmed")


def physical_request(c,q,y):
    # Deterministic canonicalization from the same raw plan, no completed
    # teacher or MILP schedule. Select one root branch using request mismatch.
    req=np.asarray(y,dtype=np.float64).copy()
    a=q[2]
    caps=c.st[:,[TC,BP,PP]]
    active=caps>1.e-6
    want=np.stack((a[T],a[C]-a[B],a[P]-a[PD]),axis=-1)
    target=want/np.maximum(caps[:,None,:],1.e-6)
    target[...,0]-=.7
    delta=np.abs(target-req[...,1:4])*caps[:,None,:]
    root=int(c.topology[-1,0])
    parent={int(v):int(p) for v,p,*_ in c.topology}
    branch=[]
    for u in range(len(c.st)):
        while parent[u]>=0 and parent[u]!=root:
            u=parent[u]
        branch.append(u)
    ids=np.asarray(branch)
    best=max(np.unique(ids),key=lambda k:float(delta[ids==k].sum()))
    mask=ids==best
    req[...,1:4]=np.where((active&mask[:,None])[:,None,:],target,req[...,1:4])
    # Preserve the frozen commitment logits for this non-learned comparator.
    return req


@contextmanager
def editor(model,threshold,arm,diagnostics):
    old=m.a.d.base
    snapshots=[]
    def invoke(net,r):
        data,c,q,y,t=old(net,r)
        if arm=="physical":
            edit=physical_request(c,q,y)
        else:
            edit=proposal(model,trace.features(c,q,y),y,threshold,arm=="programmed")
        delta=np.count_nonzero(np.abs(edit-y)>1.e-7)
        z=m.a.d.dispatch(c,edit) if delta else q
        def copied(a):return tuple(v.copy() if isinstance(v,np.ndarray) else v for v in a)
        snapshots.append((c,copied(q),copied(z),int(delta)) if diagnostics else (None,None,None,int(delta)))
        return data,c,z,edit,t
    m.a.d.base=invoke
    try:
        yield snapshots
    finally:
        m.a.d.base=old


def run(net,recipes,rank,ck,r,arm,model,th,diagnostics):
    start=perf_counter()
    if arm=="teacher":
        with ec.capture() as raw:
            data,c,_,q,_,_=e.replay(net,recipes,rank,ck,r,[])
        base,bm=tr.tail(data,c,q)
        with ec.reuse(raw[0]),tr.echo(base,"joint_branch"):
            data,c,_,z,_,_=e.replay(net,recipes,rank,ck,r,[])
        stock=float(np.max(np.abs(z[2][[Q,PQ],:,-1]-base[2][[Q,PQ],:,-1])))
        bad=np.any(z[2][SL]>base[2][SL]+1.e-7) or stock>=1.e-6
        if bad:
            p,s=base,bm
        else:
            p,s=tr.tail(data,c,z)
            if not tr.allowed(s,bm,p,base):
                p,s=base,bm
        changes=0
        grabbed=None
    else:
        ctx=nullcontext([]) if arm=="base" else editor(model,th,arm,diagnostics)
        with ctx as inp:
            data,c,_,q,_,_=e.replay(net,recipes,rank,ck,r,[])
        p,s=tr.tail(data,c,q)
        changes=inp[0][3] if inp else 0
        grabbed=inp[0] if diagnostics and inp else None
    wall=perf_counter()-start
    # Independently validated plan already exists; extra diagnosis not timed.
    diag=decoded_pressure(*grabbed[:3]) if grabbed else None
    return dict(s, warm_s=wall,request_entries=changes,pressure=diag),p


def summary(rows,arm):
    d=[q[arm] for q in rows]
    metrics={}
    for k in ("eur","ens","direct_co2_t","warm_s"):
        a=np.array([q[k]-r["base"][k] for q,r in zip(d,rows)])
        metrics[k]=dict(paired_med=float(np.median(a)),paired_p90=float(np.quantile(a,.9)),
                        total=float(a.sum()),better=int(np.count_nonzero(a< -1.e-6)),
                        worse=int(np.count_nonzero(a>1.e-6)))
    picked=sum(bool(q["passes_comparison_guard"]) for q in d)
    s=dict(metrics,passes_guard=picked,ens_worse_zones=int(sum(q["zonal_hour_worse"] for q in d)),
           no_edit=sum(q["request_entries"]==0 for q in d),
           stock_mismatch=sum(q["stock_mismatch_mwh"]>=1.e-6 for q in d))
    if arm in ("physical","student","programmed"):
        s["pressure_by_zonal_service"]={}
        for bad in (False,True):
            subset=[q["pressure"] for q in d if bool(q["zonal_hour_worse"])==bad]
            s["pressure_by_zonal_service"][str(bad)]=dict(
                n=len(subset),balanced_line_hours=sum(q["balanced_line_bad_hours"] for q in subset),
                border_bad_hours=sum(q["border_bad_hours"] for q in subset),
                balanced_excess_mwh_proxy=sum(q["balanced_excess_mwh_proxy"] for q in subset))
    return s


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cohort","checkpoint","student","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    ck2=torch.load(opt.student,weights_only=True)
    model=Student(ck2["width"]);model.load_state_dict(ck2["weights"]);model.eval()
    net,recipes=m.a.d.get_models()
    cases=json.loads(opt.cohort.read_bytes())["test"]
    ids=[q["scenario_id"] for q in cases]
    assert not set(ids)&set(ck2["train_ids"])
    protocol=opt.out/"protocol.json"
    files=(Path(__file__),Path(trace.__file__),opt.student,opt.checkpoint,opt.cohort)
    spec=dict(arms=ARMS,ids=ids,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
              development_validation=bool(set(ids)&set(ck2["validation_ids"])),reps=3,omitted_first=True)
    proto=json.dumps(spec,sort_keys=True,indent=2)
    if protocol.exists():
        assert protocol.read_bytes().decode()==proto
    else:
        protocol.write_bytes(proto.encode())
    rows=[]
    for i,rec in enumerate(cases):
        record=opt.out/(rec["scenario_id"]+".json")
        if record.exists():
            rows.append(json.loads(record.read_bytes()));continue
        row={}
        times={a:[] for a in ARMS}
        pressures={}
        r=dict(file=rec["path"],uuid=rec["scenario_id"])
        for rep in range(3):
            offset=(i+rep)%len(ARMS)
            order=ARMS[offset:]+ARMS[:offset]
            plans={}
            for arm in order:
                vals,p=run(net,recipes,rank,ck,r,arm,model,ck2["threshold"],rep==0)
                times[arm].append(vals["warm_s"])
                if rep==0:pressures[arm]=vals["pressure"]
                plans[arm]=p
                row[arm]=vals
        base=plans["base"]
        for arm,p in plans.items():
            q=row[arm]
            q["warm_s"]=median(times[arm][1:])
            q["pressure"]=pressures[arm]
            stock=float(np.max(np.abs(p[2][[Q,PQ],:,-1]-base[2][[Q,PQ],:,-1])))
            q["stock_mismatch_mwh"]=stock
            q["zonal_hour_worse"]=int(np.count_nonzero(p[2][SL]>base[2][SL]+1.e-7))
            q["passes_comparison_guard"]=bool(stock<1.e-6 and tr.allowed(q,row["base"],p,base))
        tmp=record.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(record);rows.append(row)
        print(i+1,[(a,round(row[a]["eur"]-row["base"]["eur"]),row[a]["zonal_hour_worse"])
                   for a in ARMS[1:]],flush=True)
    out={a:summary(rows,a) for a in ARMS[1:]}
    (opt.out/"summary.json").write_text(json.dumps(out,indent=2))
    print(out,flush=True)


if __name__=="__main__":
    main()
