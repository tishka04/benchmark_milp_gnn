"""Use a broader family of retirement windows after the exact same first 64 checks."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

from numba import njit
import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_storage_bridge as fwd
from .benchmark_native_shutdown_bridge_dr import deferral,recharge_later
from .benchmark_native_cache_reinvest import prefixes,tail
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_topology_cache import PathCache,install
from .benchmark_native_decoder import T,U,V,TF,TK,TD,TS,TP,TU,SL,Q,PQ,DB,as_plan
from .benchmark_low_transfer import evaluate


@njit(cache=True)
def expanded_menu(x,f,st,topo):
    reach=s.renewable_cover(x,f,topo)
    nz,nt=x[T].shape
    rows=np.empty((13*nz*nt,3),np.int64)
    score=np.empty(13*nz*nt)
    n=0
    eps=1.e-8
    for k in range(nz):
        end=0
        for a in range(nt):
            if x[U,k,a]<=.5:
                continue
            start=(a==0 or x[U,k,a-1]<=.5)
            if start:
                end=a+1
                while end<nt and x[U,k,end]>.5:
                    end+=1
            prev=st[k,TP] if a==0 else x[T,k,a-1]
            on=st[k,TU] if a==0 else x[U,k,a-1]
            if prev>st[k,TD]*on+eps:
                continue
            if a==0 and reach[k,0]+eps<x[T,k,0]:
                continue
            total=0.;missing=0.;starts=0.
            for b in range(a+1,end+1):
                h=b-1
                p=x[T,k,h]
                total+=p;missing+=max(0.,p-reach[k,h]);starts+=x[V,k,h]
                w=b-a
                if w>12 and not (start and b==end):
                    continue
                if b<nt and x[T,k,b]>st[k,TS]*x[U,k,b]+eps:
                    continue
                if total<.05 or missing>.35*total:
                    continue
                startup=st[k,TK]*(starts-(0. if b==nt else x[U,k,b]-x[V,k,b]))
                rows[n,0]=k;rows[n,1]=a;rows[n,2]=b
                score[n]=-(st[k,TF]*total+startup)*(1.-missing/total)
                n+=1
    order=np.argsort(score[:n],kind="mergesort")
    return rows[order]

def staged(c,baseline,caps):
    rd,id0=s.prepare(c,14)
    rb,ib=s.prepare(c,4)
    z=baseline
    saved={}
    cap=max(caps)
    moves=0
    reverse=0
    checks=0
    visited=set()
    original=fwd.menu(c,baseline)
    existing=set(original)
    pool=iter(original)
    late=False
    accepted_new=0
    while True:
        if checks in caps and checks not in saved:
            saved[checks]=z
        if checks>=cap:
            break
        if checks>=64 and not late:
            expanded=expanded_menu(baseline[2],baseline[4],c.st,c.topology)
            pool=iter(tuple(map(int,v)) for v in expanded)
            late=True
        try:
            k,a,b=next(pool)
        except StopIteration:
            break
        key=(k,a,b)
        if key in visited:
            continue
        if not np.all(z[2][U,k,a:b]>.5):
            continue
        visited.add(key)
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
        accepted_new+=int(key not in existing)
    for n in caps:
        if n not in saved:
            assert checks<=n
            saved[n]=z
    return saved,checks,accepted_new

def run(net,recipes,rank,ck,r,arm):
    with install(PathCache()):
        data,c,q=s.plan(net,recipes,rank,ck,r,"mixed");q,*_=s.apply(c,q,"cover",128)
        if arm=="old":
            states,n=prefixes(c,q,(64,96,128))
            accepted_new=0
        else:
            states,n,accepted_new=staged(c,q,(64,96,128))
        base=tail(c,states[64])
        best=base
        selected=64
        seen={id(states[64])}
        for cap in (96,128):
            if id(states[cap]) in seen:continue
            seen.add(id(states[cap]))
            curr=tail(c,states[cap])
            if guard(c,base,curr,True) and curr[0]<best[0]-1.e-7:
                best=curr;selected=cap
        return data,c,best,base,n,selected,accepted_new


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
        times={a:[] for a in ("old","expanded")}
        out={}
        for rep in range(5):
            for a in (("old","expanded") if (i+rep)%2==0 else ("expanded","old")):
                t=perf_counter();out[a]=run(net,recipes,rank,ck,r,a);times[a].append(perf_counter()-t)
        data,c,old,old64,n,cap,_=out["old"]
        _,_,new,new64,p,chosen,k=out["expanded"]
        assert old64[:2]==new64[:2] and all(np.array_equal(old64[j],new64[j]) for j in (2,3,4,5))
        assert guard(c,new64,new,True)
        m=d.build_uc_model(data)
        rec=dict(r,same_base=True,old_checks=n,new_checks=p,old_cap=cap,selected_cap=chosen,new_width_accepted=k,
                 worse_node_hours=int((new[2][SL]>old[2][SL]+1.e-8).sum()))
        prior=None
        ua=None
        for a,w in (("old",old),("expanded",new)):
            if prior is None or prior[:2]!=w[:2] or any(not np.array_equal(prior[j],w[j]) for j in (2,3,4,5)):
                ua=evaluate(data,as_plan(w),model=m)
                assert not ua["infeasibilities"] and np.isclose(ua["objective"],w[0],rtol=1.e-10,atol=1.e-4)
            rec[a]=dict(d.metrics(c,w,float(np.median(times[a][1:]))),audit=ua["max_violation"])
            prior=w
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,k,cap,chosen,round(rec["expanded"]["eur"]-rec["old"]["eur"]),flush=True)
    rep=dict(n=len(rows),same_64=sum(r["same_base"] for r in rows),
             accepted_new_width_cases=sum(r["new_width_accepted"]>0 for r in rows),
             worse_nodal_service_cases=sum(r["worse_node_hours"]>0 for r in rows),
             max_audit=max(r[a]["audit"] for r in rows for a in ("old","expanded")))
    rep["expanded__old"]={}
    for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
        z=np.array([r["expanded"][k]-r["old"][k] for r in rows])
        rep["expanded__old"][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                     wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()

