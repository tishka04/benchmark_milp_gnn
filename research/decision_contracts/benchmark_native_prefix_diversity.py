"""Spend the same exact-check budget on diverse shutdown contracts."""
import argparse
from contextlib import contextmanager
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_nuclear_storage_credit as b
from . import benchmark_native_reinvest_service as ri
from . import benchmark_native_shutdown_storage_bridge as fwd
from .benchmark_native_anchor_credit_uprate import apply
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_topology_cache import install


def reorder(c,menu,kind):
    if kind=="plain":return menu
    par=np.full(len(c.st),-1,dtype=np.int64)
    for k,p,*_ in c.topology:
        par[int(k)]=int(p)
    def bucket(q):
        z,a,e=q
        if kind=="unit":
            return z
        p=par[z] if par[z]>=0 else z
        p=par[p] if par[p]>=0 else p
        return p,a//6
    keep=menu[:16] if kind=="mixed" else []
    rest=menu[len(keep):]
    counts={}
    for q in keep:
        k=bucket(q);counts[k]=counts.get(k,0)+1
    order=[]
    for i,q in enumerate(rest):
        k=bucket(q)
        n=counts.get(k,0)
        counts[k]=n+1
        order.append((n,i,q))
    return list(keep)+[q for n,i,q in sorted(order)]


@contextmanager
def ordering(c,menu,kind):
    old=fwd.menu
    fwd.menu=lambda c1,q:reorder(c1,menu,kind)
    try:yield
    finally:fwd.menu=old


def run(c,q,memo,menu,kind):
    with ordering(c,menu,kind),install(memo):
        snaps,checks=ri.prefixes(c,q,(64,96,128))
        base=ri.tail(c,snaps[64])
        best=base
        seen={id(snaps[64])}
        for cap in (96,128):
            if id(snaps[cap]) in seen:continue
            seen.add(id(snaps[cap]))
            nxt=ri.tail(c,snaps[cap])
            if guard(c,base,nxt,True) and nxt[0]<best[0]-1.e-7:best=nxt
    q=b.extend(c,best,14,memo)
    t,_,_=b.apply_tree(c,q,False)
    q,_,_=b.policy(c,q,memo(c,14),memo(c,4),"bridge",t)
    return apply(c,q,"either")[0],checks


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
    arms=("plain","unit","corridor","mixed")
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            memo=b.PathCache()
            with install(memo):
                data,c,q=ri.s.plan(net,recipes,rank,ck,r,"mixed")
                q,*_=ri.s.apply(c,q,"cover",128)
            menu=fwd.menu(c,q)
            model=b.d.build_uc_model(data)
            row=dict(r,menu=len(menu))
            times={m:[] for m in arms};out={}
            for rep in range(5):
                for m in (arms if (i+rep)%2==0 else arms[::-1]):
                    t=perf_counter();out[m]=run(c,q,memo,menu,m);times[m].append(perf_counter()-t)
            main=out["plain"][0]
            for m,(w,k) in out.items():
                row[m]=dict(b.validate(data,c,w,model,median(times[m][1:])),checks=int(k),
                            safe=bool(guard(c,main,w,True)))
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(m,row[m]["checks"],row[m]["safe"],round(row[m]["eur"]-row["plain"]["eur"]))
                   for m in arms],flush=True)
    s=dict(n=len(rows),max_audit=max(r[m]["audit"] for r in rows for m in arms))
    for m in arms[1:]:
        rr=s[m]=dict(safe=sum(r[m]["safe"] for r in rows))
        for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports","checks"):
            v=np.array([r[m][k]-r["plain"][k] for r in rows])
            kept=np.array([d if r[m]["safe"] else 0. for d,r in zip(v,rows,strict=True)])
            rr[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                       guarded_total=float(kept.sum()),lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(s,indent=2))
    print(s,flush=True)


if __name__=="__main__":
    main()