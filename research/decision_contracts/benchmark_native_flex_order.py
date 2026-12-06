"""Measure non-commutativity of physical correction layers at matched work."""
import argparse,json,logging
from itertools import permutations
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_storage_thermal_distill import source
from .benchmark_native_storage_thermal_shared_paths import shared
from .benchmark_native_storage_cancel import cancel,prepare
from .benchmark_native_dr_cancel import undo

ARMS=tuple("".join(p) for p in permutations("TCD"))

def sequence(c,q,order):
    _,(z,_)=shared(c,q) if order[0]=="T" else ((None,None),(q,0))
    rest=order[1:] if order[0]=="T" else order
    rr,ix=prepare(c,4)
    for act in rest:
        if act=="T":
            _,(z,_)=shared(c,z)
        elif act=="C":
            v,f,g,_=cancel(z[2],z[4],c.st,c.costs,rr,ix,False)
            z=(z[0]-g,z[1],v,z[3],f,z[5])
        elif act=="D":
            v,f,b,g,_,_=undo(z[2],z[4],z[3],c.st,c.costs,c.dr_cost,rr,ix,True)
            z=(z[0]-g,z[1],v,b,f,z[5])
    return z

def stats(r,a,b,k):
    x=np.array([v[a][k]-v[b][k] for v in r])
    return dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for n in ("cohort","checkpoint","out"):
        a.add_argument("--"+n,type=Path,required=True)
    opt=a.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=source(net,recipes,rank,ck,r)
        model=d.build_uc_model(data)
        rec=dict(r)
        rec["initial"]=dict(d.metrics(c,q,0.),audit=d.audit_physical(data,q,model=model))
        j=i%len(ARMS)
        for arm in ARMS[j:]+ARMS[:j]:
            times=[]
            for _ in range(4):
                t=perf_counter()
                plan=sequence(c,q,arm)
                times.append(perf_counter()-t)
            rec[arm]=dict(d.metrics(c,plan,float(np.median(times[1:]))),audit=d.audit_physical(data,plan,model=model))
            assert abs(rec[arm]["ens"]-rec["initial"]["ens"])<1.e-6
            assert rec[arm]["eur"]<=rec["initial"]["eur"]+1.e-6
            assert rec[arm]["direct_co2_t"]<=rec["initial"]["direct_co2_t"]+1.e-6
        valid=[x for x in ARMS if rec[x]["direct_co2_t"]<=rec["TCD"]["direct_co2_t"]+1.e-6]
        chosen=min(valid,key=lambda x:(round(rec[x]["eur"],6),x!="TCD",x))
        rec["oracle"]=dict(rec[chosen],selected=chosen)
        rec["oracle"]["seconds"]=sum(rec[a]["seconds"] for a in ARMS)
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print(i+1,chosen,round(rec["oracle"]["eur"]-rec["TCD"]["eur"]),flush=True)
        rows.append(rec)
    rep={"n":len(rows),"max_audit":max(r[a]["audit"] for r in rows for a in ("initial",)+ARMS),
         "oracle_count":{a:sum(r["oracle"]["selected"]==a for r in rows) for a in ARMS}}
    for arm in ARMS+("oracle",):
        rep[arm+"__TCD"]={k:stats(rows,arm,"TCD",k) for k in ("eur","ens","direct_co2_t","seconds")}
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
