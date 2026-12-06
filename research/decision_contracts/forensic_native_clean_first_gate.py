"""Screening study: predict expensive replay benefit from two cheap raw plans."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch

from . import benchmark_native_clean_first_local as d
from .benchmark_native_route_service_tree import route_service
m=d.m

def features(c,q,z):
    x,f,delta,_=route_service(q[2],q[4],c.topology,c.costs,False)
    y,g,adj,_=route_service(z[2],z[4],c.topology,c.costs,False)
    dt=c.costs[0]
    dr=(z[0]-adj)-(q[0]-delta);dp=z[0]-q[0]
    ue=(y[m.SL]-x[m.SL])*dt
    return dict(raw=float(dp),routed=float(dr),routed_operating=float(dr-c.costs[3]*ue.sum()),
                ens=float(ue.sum()),local_ens_positive=float(np.maximum(0.,ue).sum()),
                fuel=float((y[m.T]-x[m.T]).sum()*dt),base_paid=float(abs(q[0]-delta)),
                demand=float(c.dyn[:,:,0].sum()*dt))

def compile_gate():
    # Predeclared coarse grid; no additional fitting on the independent cohort.
    for feature in ("raw","routed","routed_operating"):
        for tolerance in (-2.,-.5,0.,.5,2.,10.):
            for ens in ("all","service","local"):
                yield feature,tolerance,ens

def active(r,spec):
    feat,tol,ens=spec
    return bool(r["edits"] and (r[feat]/max(1.,r["demand"]))<=tol and
                (ens=="all" or r["ens"]<=1.e-6*(r["demand"] if ens=="service" else 1.)) and
                (ens!="local" or r["local_ens_positive"]<=1.e-6))

def report(rows,spec):
    checks=np.array([active(r,spec) if spec else bool(r["edits"]) for r in rows])
    gains=np.array([r["cost_saved"] for r in rows])
    carbon=np.array([r["carbon_saved"] for r in rows])
    service=np.array([r["ens_saved"] for r in rows])
    return dict(trials=int(checks.sum()),n=len(rows),hits=int(np.sum(checks&(gains>1.e-6))),
                cost=float(gains[checks].sum()),co2=float(carbon[checks].sum()),
                ens=float(service[checks].sum()),
                capture=float(gains[checks].sum()/max(1.,gains.sum())),
                p50_ms=float(1000*median(r["elapsed"] for r in rows)),
                p90_ms=float(1000*np.quantile([r["elapsed"] for r in rows],.9)))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for x in ("dev","dev-results","test","test-results","checkpoint","out"):
        parser.add_argument("--"+x,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    net,_=m.a.d.get_models()
    dev=json.loads(opt.dev.read_bytes())["test"]; test=json.loads(opt.test.read_bytes())["test"]
    assert {r["scenario_id"] for r in dev}.isdisjoint(r["scenario_id"] for r in test)
    protocol=opt.out/"protocol.json"
    frozen=json.dumps(dict(ids=[it["scenario_id"] for it in dev+test],
                           code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if protocol.exists():assert protocol.read_text()==frozen
    else:protocol.write_text(frozen)
    # A cached saved full-replay outcome supplies the label. It is the physical
    # comparator only, never HiGHS or any external optimized schedule.
    datasets={}
    for name,pool,ref in (("dev",dev,opt.dev_results),("test",test,opt.test_results)):
        rows=[]
        for it in pool:
            uid=it["scenario_id"];dst=opt.out/(uid+".json")
            if dst.exists():
                row=json.loads(dst.read_bytes())
            else:
                r=dict(file=it["path"],uuid=uid)
                times=[]
                for _ in range(3):
                    t=perf_counter()
                    _,c,q,y,_=m.a.d.base(net,r)
                    begin=perf_counter()
                    signal,edits,_,cover=d.local_propose(c,q,y,"ranked")
                    z=m.a.d.dispatch(c,signal) if edits else q
                    feat=features(c,q,z)
                    times.append(perf_counter()-begin)
                outcome=json.loads((ref/(uid+".json")).read_bytes())
                assert edits==outcome["ranked"]["edited"]
                row=dict(feat,edits=edits,coverage=cover,elapsed=median(times[1:]),
                         cost_saved=outcome["base"]["eur"]-outcome["ranked"]["eur"],
                         carbon_saved=outcome["base"]["direct_co2_t"]-outcome["ranked"]["direct_co2_t"],
                         ens_saved=outcome["base"]["ens"]-outcome["ranked"]["ens"])
                tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
            rows.append(row)
        datasets[name]=rows
        print(name,len(rows),flush=True)
    full=report(datasets["dev"],None)
    candidates=[(report(datasets["dev"],s),s) for s in compile_gate()]
    chosen=[(v["trials"],-v["cost"],s) for v,s in candidates if v["capture"]>=.8]
    spec=min(chosen)[2] if chosen else None
    ans=dict(gate=spec,dev=dict(all=full,gated=report(datasets["dev"],spec)),
             test=dict(all=report(datasets["test"],None),gated=report(datasets["test"],spec)))
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()