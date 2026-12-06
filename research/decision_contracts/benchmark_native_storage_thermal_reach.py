"""Storage thermal substitution at 4 and 8 line hops, including residual staging."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_storage_thermal_skip as s
from .benchmark_native_storage_thermal_distill import source
from .benchmark_native_storage_thermal import prepare
from .benchmark_native_decoder import T,U,SL,Q,PQ

def move(c,q,depth):
    rr,ix=prepare(c,depth)
    x,f,g,k=s.bridge4(q[2],q[4],c.st,c.costs,rr,ix,True)
    return (q[0]-g,q[1],x,q[3],f,q[5]),int(k)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        p.add_argument("--"+a,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=[]
    arms=("hop4","hop8","staged")
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=source(net,recipes,rank,ck,r)
        model=d.build_uc_model(data)
        rec=dict(r)
        rec["base"]=dict(d.metrics(c,q,0.),moves=0,audit=d.audit_physical(data,q,model=model))
        j=i%len(arms)
        for arm in arms[j:]+arms[:j]:
            times=[]
            for _ in range(5):
                t=perf_counter()
                if arm=="hop4":
                    plan,k=move(c,q,4)
                elif arm=="hop8":
                    plan,k=move(c,q,8)
                else:
                    first,k0=move(c,q,4)
                    plan,k1=move(c,first,8)
                    k=k0+k1
                times.append(perf_counter()-t)
            for x in (U,SL):
                assert np.array_equal(plan[2][x],q[2][x])
            for x in (Q,PQ):
                assert np.array_equal(plan[2][x,:,-1],q[2][x,:,-1])
            rec[arm]=dict(d.metrics(c,plan,float(np.median(times[1:]))),moves=k,
                          audit=d.audit_physical(data,plan,model=model))
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print(i+1,[(a,rec[a]["moves"],round(rec[a]["eur"]-rec["base"]["eur"])) for a in arms],flush=True)
        rows.append(rec)
    rep={"n":len(rows),"max_audit":max(r[a]["audit"] for r in rows for a in ("base",)+arms)}
    for a,b in (("hop4","base"),("hop8","hop4"),("staged","hop4")):
        ab=rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            ab[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                       wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
