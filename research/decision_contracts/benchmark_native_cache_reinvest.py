"""Use saved path-enumeration time for more exact candidate checks without worsening service."""
import argparse
from contextlib import nullcontext
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_storage_bridge as fwd
from .benchmark_native_shutdown_bridge_dr import deferral,recharge_later
from .benchmark_native_dr_service import recover_service
from .benchmark_native_storage_export import shift_export
from .benchmark_native_storage_export_reverse import reverse_export
from .benchmark_native_signal_portfolio import final,guard
from .benchmark_native_topology_cache import PathCache,install
from .benchmark_native_decoder import U,SL,Q,PQ,DB,as_plan
from .benchmark_low_transfer import evaluate


def prefixes(c,baseline,caps):
    rd,id0=s.prepare(c,14)
    rb,ib=s.prepare(c,4)
    z=baseline
    saved={}
    cap=max(caps)
    moves=0
    reverse=0
    checks=0
    for k,a,b in fwd.menu(c,baseline):
        if checks in caps and checks not in saved:
            saved[checks]=z
        if checks>=cap:
            break
        if not np.all(z[2][U,k,a:b]>.5):
            continue
        checks+=1
        ok,x,f,g,need=fwd.direct_prefix(z[2],z[4],c.st,c.costs,rd,id0,k,a,b)
        if not ok:
            continue
        n=0
        blocks=z[3]
        if need>fwd.EPS:
            x,f,h,_=fwd.bridge4(x,f,c.st,c.costs,rb,ib,True,x[SL]>fwd.EPS)
            if np.max(x[SL])>fwd.EPS:
                x,f,j,n=recharge_later(x,f,c.st,c.costs,rb,ib)
                h+=j
            if np.max(x[SL])>fwd.EPS:
                x,f,blocks,j,n=deferral(x,f,blocks,c.st,c.dyn,c.costs,c.block,c.dr_cost,rb,ib)
                h+=j
            else:
                n=0
            if np.max(x[SL])>fwd.EPS:
                continue
            g+=h-c.costs[3]*(need-x[SL].sum())*c.costs[0]
        if g<=fwd.EPS:
            continue
        x[SL]=z[2][SL]
        if not (np.array_equal(x[Q,:,-1],z[2][Q,:,-1]) and
                np.array_equal(x[PQ,:,-1],z[2][PQ,:,-1])):
            raise AssertionError("Terminal SOC changed")
        assert np.array_equal(x[DB,:,-1],z[2][DB,:,-1])
        z=(z[0]-g,z[1],x,blocks,f,z[5])
        reverse+=int(n>0)
        moves+=1
    for n in caps:
        if n not in saved:
            assert checks<=n
            saved[n]=z
    return saved,checks

def tail(c,q):
    q,*_=recover_service(c,q,8,True)
    root=int(c.topology[-1,0])
    rr,ix=s.prepare(c,8)
    x,f,m,g,_=shift_export(q[2],q[4],q[5],c.st,c.costs,rr,ix,root)
    x,f,m,h,_,_=reverse_export(x,f,m,c.st,c.costs,rr,ix,root,False)
    return (q[0]-g-h,q[1],x,q[3],f,m)


def run(net,recipes,rank,ck,r,arm):
    memo=PathCache()
    with nullcontext() if arm=="old64" else install(memo):
        data,c,q=s.plan(net,recipes,rank,ck,r,"mixed")
        if arm!="extended":
            return data,c,final(c,q),64,None
        q,*_=s.apply(c,q,"cover",128)
        stages,checks=prefixes(c,q,(64,96,128))
        base=tail(c,stages[64])
        best=base
        selected=64
        realized=[]
        for cap in (96,128):
            if stages[cap] is stages[selected]:
                realized.append((cap,0.,0.,True))
                continue
            next_plan=tail(c,stages[cap])
            allowed=guard(c,base,next_plan,True)
            realized.append((cap,float(next_plan[0]-base[0]),float(next_plan[1]-base[1]),bool(allowed)))
            if allowed and next_plan[0]<best[0]-1.e-7:
                best=next_plan;selected=cap
        return data,c,best,selected,(base,checks,realized)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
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
        times={}
        outputs={}
        names=("old64","cache64","extended")
        for a in names:times[a]=[]
        for rep in range(5):
            for a in (names if (i+rep)%2==0 else names[::-1]):
                t=perf_counter();outputs[a]=run(net,recipes,rank,ck,r,a);times[a].append(perf_counter()-t)
        data,c,base,_,_=outputs["old64"]
        ordinary=outputs["cache64"][2]
        extended=outputs["extended"][2]
        shared,checks,raw=outputs["extended"][4]
        assert base[:2]==ordinary[:2]==shared[:2]
        assert all(np.array_equal(base[k],ordinary[k]) and np.array_equal(base[k],shared[k]) for k in (2,3,4,5))
        assert guard(c,base,extended,True)
        m=d.build_uc_model(data)
        rec=dict(r,prefix_checks=checks,raw_prefixes=raw)
        base_audit=evaluate(data,as_plan(base),model=m)
        assert not base_audit["infeasibilities"] and np.isclose(base_audit["objective"],base[0],rtol=1.e-10,atol=1.e-4)
        for a in names:
            w=outputs[a][2]
            identical=w[:2]==base[:2] and all(np.array_equal(w[j],base[j]) for j in (2,3,4,5))
            audit=base_audit if identical else evaluate(data,as_plan(w),model=m)
            assert not audit["infeasibilities"] and np.isclose(audit["objective"],w[0],rtol=1.e-10,atol=1.e-4)
            rec[a]=dict(d.metrics(c,w,float(np.median(times[a][1:]))),
                        selected_cap=outputs[a][3],audit=audit["max_violation"])
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,checks,rec["extended"]["selected_cap"],round(rec["extended"]["eur"]-rec["old64"]["eur"]),
              round(1000*(rec["extended"]["seconds"]-rec["old64"]["seconds"]),2),flush=True)
    rep=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("old64","cache64","extended")),
             selected={k:sum(r["extended"]["selected_cap"]==k for r in rows) for k in (64,96,128)})
    for a,b in (("cache64","old64"),("extended","cache64"),("extended","old64")):
        rep[a+"__"+b]={}
        for k in ("eur","eur_excl_ens","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            z=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                  wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()

