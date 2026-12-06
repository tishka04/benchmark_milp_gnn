"""Continue exact verifications only when the 128-check incumbent improved."""
import argparse
from collections import Counter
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
from .benchmark_native_cache_reinvest import tail
from .benchmark_native_continue_shutdown import run as original,validate
from .benchmark_native_decoder import U,SL,Q,PQ,DB
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_topology_cache import PathCache, install


def checkpoints(c,baseline,caps):
    rd,id0=s.prepare(c,14)
    rb,ib=s.prepare(c,4)
    z=baseline
    saved={}
    cap=max(caps)
    checks=0
    for k,a,b in fwd.menu(c,baseline):
        if checks in caps and checks not in saved:
            saved[checks]=z
            yield checks,z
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
    for n in caps:
        if n not in saved:
            assert checks<=n
            saved[n]=z
            yield n,z

def run(net,recipes,rank,ck,rec,arm):
    with install(PathCache()):
        data,c,seed=s.plan(net,recipes,rank,ck,rec,"mixed")
        seed,*_=s.apply(c,seed,"cover",128)
        caps=(64,96,128) if arm=="control" else (64,96,128,160,192)
        g=checkpoints(c,seed,caps)
        _,q=next(g)
        best=base=tail(c,q)
        seen={id(q):q}
        old=None
        selected=64
        for n,q in g:
            if id(q) not in seen:
                seen[id(q)]=q
                z=tail(c,q)
                if z[0]<best[0]-1.e-7 and guard(c,base if n<=128 else old,z,True):
                    best=z
                    selected=n
            if n==128:
                old=best
                if arm=="adaptive" and selected!=128:
                    break
        return data,c,best,selected


def identical(a,b):
    return a[:2]==b[:2] and all(np.array_equal(a[i],b[i]) for i in (2,3,4,5))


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
    arms=("control","full","adaptive")
    rows=[]
    for i,rec in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(rec["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        times={a:[] for a in arms}
        plans={}
        for rep in range(7):
            shift=(i+rep)%3
            order=arms[shift:]+arms[:shift]
            if (i+rep)//3%2:order=order[::-1]
            for a in order:
                t=perf_counter();plans[a]=run(net,recipes,rank,ck,rec,a);times[a].append(perf_counter()-t)
        data,c,base,control_cap=plans["control"]
        full,full_cap=plans["full"][2:]
        adaptive,a_cap=plans["adaptive"][2:]
        _,_,ref,ref_cap,_,ref_base,_=original(net,recipes,rank,ck,rec,True)
        assert identical(ref,full) and full_cap==ref_cap and identical(ref_base,base)
        assert identical(adaptive,full if control_cap==128 else base)
        assert guard(c,base,adaptive,True)
        m=d.build_uc_model(data)
        row=dict(rec,control_cap=control_cap,full_cap=full_cap,adaptive_cap=a_cap,continued=control_cap==128)
        for a in arms:
            row[a]=validate(data,c,plans[a][2],m,float(np.median(times[a][1:])))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,control_cap,full_cap,a_cap,round(adaptive[0]-base[0]),flush=True)
    summary=dict(n=len(rows),continued=sum(r["continued"] for r in rows),
                 audit=max(r[a]["audit"] for r in rows for a in arms))
    for a,b in (("adaptive","control"),("adaptive","full"),("full","control")):
        m=summary[a+"__"+b]={}
        for k in ("eur","eur_excl_ens","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
            v=np.array([r[a][k]-r[b][k] for r in rows])
            m[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),
                      lower=int((v< -1.e-7).sum()),higher=int((v>1.e-7).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__=="__main__":
    main()
