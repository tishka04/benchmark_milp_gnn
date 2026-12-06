"""Cancel a storage cycle when clean supply can replace the discharge without raising exports."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_storage_cancel import reverse_room,thermal_room,room_path,send_path,WW,SW,WI,SO,C,B,Q,P,PD,PQ,BC,BR,PC,PR,T,U,TF,SL
from .benchmark_native_decoder import O,N,NK
from .benchmark_native_export_nuclear import nuclear_headroom
from .benchmark_native_anchor_credit_uprate import apply
from .benchmark_native_signal_portfolio import guard

from .benchmark_native_cancel_clean_screen import cancel_clean

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    arms=("base","route4","route8","route14","route4_then14")
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            memo=b.PathCache()
            data,c,q=b.base_plan(net,recipes,rank,ck,r,memo)
            q=b.extend(c,q,14,memo)
            t,_,_=b.apply_tree(c,q,False)
            q,_,_=b.policy(c,q,memo(c,14),memo(c,4),"bridge",t)
            q=apply(c,q,"either")[0]
            paths={k:memo(c,k) for k in (4,8,14)}
            model=b.d.build_uc_model(data)
            row=dict(r,base=b.validate(data,c,q,model,0.))
            times={m:[] for m in arms[1:]};plans={}
            for rep in range(5):
                for m in (arms[1:] if (i+rep)%2==0 else arms[:0:-1]):
                    t0=perf_counter()
                    if m=="route4_then14":
                        a,fa,ga,ka,sa=cancel_clean(q[2],q[4],c.st,c.costs,*paths[4],True)
                        x,f,g,k,s=cancel_clean(a,fa,c.st,c.costs,*paths[14],True)
                        g+=ga;k+=ka;s+=sa
                    else:
                        x,f,g,k,s=cancel_clean(q[2],q[4],c.st,c.costs,*paths[int(m[5:])],True)
                    times[m].append(perf_counter()-t0)
                    plans[m]=((q[0]-g,q[1],x,q[3],f,q[5]),k,s)

            for label,(w,k,s) in plans.items():
                assert guard(c,q,w,True)
                assert np.array_equal(w[2][[U,SL]],q[2][[U,SL]])
                assert np.allclose(w[2][[Q,PQ],:,-1],q[2][[Q,PQ],:,-1],atol=1.e-8,rtol=0.)
                row[label]=dict(b.validate(data,c,w,model,median(times[label][1:])),moves=int(k),skips=int(s))
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(m,row[m]["moves"],round(row[m]["eur"]-row["base"]["eur"])) for m in arms[1:]],flush=True)
    summ=dict(n=len(rows),max_audit=max(r[m]["audit"] for r in rows for m in arms))
    for m,b0 in (("route4","base"),("route8","route4"),("route14","route4"),("route4_then14","route4"),("route4_then14","route14")):
        rr=summ[m+"__"+b0]={}
        for k in ("eur","ens","direct_co2_t","seconds","cycle_mwh"):
            v=np.array([r[m][k]-r[b0][k] for r in rows])
            rr[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                       lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)

if __name__=="__main__":
    main()