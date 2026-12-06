"""Share path enumeration across four- and eight-line storage passes exactly."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_storage_thermal_skip as s
from .benchmark_native_storage_thermal_reach import move
from .benchmark_native_storage_thermal_distill import source
from .benchmark_native_storage_thermal import prepare

@njit(cache=True)
def restrict(rr,ix,depth):
    result=np.full_like(ix,-1)
    for k in range(ix.shape[0]):
        n=0
        for ri in ix[k]:
            if ri<0:break
            if rr[ri,depth+1,0]>=0:continue
            result[k,n]=ri
            n+=1
    return result

def old(c,q):
    b,k0=move(c,q,4)
    a,k1=move(c,b,8)
    return (b,k0),(a,k1)

def shared(c,q):
    rr,ix=prepare(c,8)
    ix4=restrict(rr,ix,4)
    x,f,g,k=s.bridge4(q[2],q[4],c.st,c.costs,rr,ix4,True)
    b=(q[0]-g,q[1],x,q[3],f,q[5])
    x,f,g,k1=s.bridge4(b[2],b[4],c.st,c.costs,rr,ix,True)
    a=(b[0]-g,b[1],x,b[3],f,b[5])
    return (b,int(k)),(a,int(k1))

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
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=source(net,recipes,rank,ck,r)
        r4,j4=prepare(c,4); r8,j8=prepare(c,8); rj=restrict(r8,j8,4)
        for k in range(len(j4)):
            assert np.array_equal(r4[j4[k,j4[k]>=0]],r8[rj[k,rj[k]>=0],:5])
        runs={"old":old,"shared":shared}
        times={a:[] for a in runs}
        ans={}
        for rep in range(7):
            names=tuple(runs) if (rep+i)%2==0 else tuple(reversed(runs))
            for a in names:
                t=perf_counter()
                ans[a]=runs[a](c,q)
                times[a].append(perf_counter()-t)
        for (x,k),(y,l) in zip(ans["old"],ans["shared"]):
            assert k==l and x[0]==y[0]
            assert all(np.array_equal(x[z],y[z]) for z in range(2,6))
        rec=dict(r,audit=d.audit_physical(data,y,model=d.build_uc_model(data)),
                 times={a:float(np.median(v[1:])) for a,v in times.items()})
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print(i+1,rec["times"],flush=True)
        rows.append(rec)
    delta=np.array([r["times"]["shared"]-r["times"]["old"] for r in rows])
    rep={"n":len(rows),"max_audit":max(r["audit"] for r in rows),
         "med_by_arm":{a:float(np.median([r["times"][a] for r in rows])) for a in ("old","shared")},
         "paired_seconds_delta":dict(med=float(np.median(delta)),p90=float(np.quantile(delta,.9)),
                                     wins=int((delta<0).sum()),losses=int((delta>0).sum()))}
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
