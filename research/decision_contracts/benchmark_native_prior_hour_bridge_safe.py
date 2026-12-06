"""Use a bridge candidate only in an otherwise unused strict verification slot."""
import argparse
from collections import Counter
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_continue_shutdown import validate
from .benchmark_native_coordinate import tb
from .benchmark_native_decoder import T,U,V,TR,TS,TD,TM,TP,TU,TF,TK,SL
from .benchmark_native_nuclear_thermal_tree import apply_tree
from .benchmark_native_prior_hour_shutdown import trial
from .benchmark_native_reinvest_service import base_plan,extend
from .benchmark_native_service_nuclear import route_nuclear
from .benchmark_native_shutdown_storage_bridge import direct_prefix,bridge4
from .benchmark_native_shutdown_bridge_dr import deferral,recharge_later
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_topology_cache import PathCache
from .collect_native_prior_hour_proposals import menu
from .screen_native_prior_hour_shutdown import clean_cover


@njit(cache=True)
def relaxed_menu(x,f,st,topo,rr,ix):
    n,nt=x[T].shape
    cover=clean_cover(x,f,st,topo)
    blocked,early_ok,donor_ok,cover_ok=0,0,0,0
    actions=[]
    for k in range(n):
        end=0
        for a in range(1,nt):
            if x[U,k,a-1]<.5 or x[U,k,a]<.5:
                continue
            h=a-1
            stop=st[k,TD]*x[U,k,h]
            need=x[T,k,h]-stop
            if need<=1e-8:
                continue
            if end<=a:
                end=a+1
                while end<nt and x[U,k,end]>.5:
                    end+=1
            # At the pre-hour, preserve the previous transition and the minimum.
            prev=st[k,TP] if h==0 else x[T,k,h-1]
            on=st[k,TU] if h==0 else x[U,k,h-1]
            w=on-x[U,k,h]+x[V,k,h]
            lo=max(st[k,TM]*x[U,k,h],prev-st[k,TR]*x[U,k,h]-st[k,TD]*w)
            can_lower=stop>=lo-1e-8
            donor=-1
            if can_lower:
                for ri in ix[k]:
                    if ri<0:break
                    route=rr[ri];j=int(route[0,0])
                    if j==k or x[U,j,h]<.5 or abs(st[j,TF]-st[k,TF])>1e-8:
                        continue
                    _,hi=tb(x,st,j,h)
                    if min(hi-x[T,j,h],room_path(f,route,h))>=need-1e-8:
                        donor=j
                        break
            for b in range(a+1,end+1):
                if b-a not in (1,3,6) and b!=end:
                    continue
                if b<nt and x[T,k,b]>st[k,TS]*x[U,k,b]+1e-8:
                    continue
                blocked+=1
                if not can_lower:continue
                early_ok+=1
                if donor<0:continue
                donor_ok+=1
                p=x[T,k,a:b]
                missing=np.maximum(0.,p-cover[k,a:b]).sum()
                if missing<=1.e-6 or missing>.35*p.sum():continue
                if st[k,TF]*p.sum()<=st[k,TK]*(x[U,k,b]-x[V,k,b] if b<nt else 0.):
                    continue
                cover_ok+=1
                vol=p.sum()
                start=st[k,TK]*(x[U,k,b]-x[V,k,b] if b<nt else 0.)
                cmin=np.min(cover[k,a:b]-p)
                cavg=np.mean(cover[k,a:b]-p)
                actions.append((float(k),float(a),float(b),float(donor),need,
                                vol,start,cmin,cavg,st[k,TF],missing))
    return actions

def bridge_trial(c,q,paths,short_paths,action):
    k,a,b,j=map(int,action[:4])
    if k<0:
        return q,"no_candidate"
    h=a-1
    x,f=q[2].copy(),q[4].copy()
    dm=x[T,k,h]-c.st[k,TD]*x[U,k,h]
    assert dm>1e-8 and x[U,k,h]>.5 and x[U,j,h]>.5
    assert abs(c.st[k,TF]-c.st[j,TF])<1e-8
    rr,ix=paths
    p=next(rr[ri] for ri in ix[k] if ri>=0 and int(rr[ri,0,0])==j)
    _,hi=tb(x,c.st,j,h)
    assert min(hi-x[T,j,h],room_path(f,p,h))>=dm-1.e-8
    prev=c.st[k,TP] if h==0 else x[T,k,h-1]
    on=c.st[k,TU] if h==0 else x[U,k,h-1]
    floor=max(c.st[k,TM]*x[U,k,h],prev-c.st[k,TR]*x[U,k,h]
              -c.st[k,TD]*(on-x[U,k,h]+x[V,k,h]))
    assert x[T,k,h]-dm>=floor-1e-8
    x[T,k,h]-=dm
    x[T,j,h]+=dm
    send_path(f,p,h,dm)
    ok,x,f,g,missing=direct_prefix(x,f,c.st,c.costs,rr,ix,k,a,b)
    if not ok:
        return q,"boundary"
    blocks=q[3]
    if missing>1.e-8:
        x,f,recovery,_=route_nuclear(x,f,c.topology,c.st,c.costs,False)
        if np.max(x[SL])>1.e-8:
            rp,ixp=short_paths
            x,f,j,_=bridge4(x,f,c.st,c.costs,rp,ixp,True,x[SL]>1.e-8)
            recovery+=j
            if np.max(x[SL])>1.e-8:
                x,f,j,_=recharge_later(x,f,c.st,c.costs,rp,ixp)
                recovery+=j
            if np.max(x[SL])>1.e-8:
                x,f,blocks,j,_=deferral(x,f,blocks,c.st,c.dyn,c.costs,c.block,c.dr_cost,rp,ixp)
                recovery+=j
        if np.max(x[SL])>1.e-8:
            return q,"uncovered"
        g+=recovery-c.costs[3]*missing*c.costs[0]
    x[SL]=q[2][SL]
    y=(q[0]-g,q[1],x,blocks,f,q[5])
    if not guard(c,q,y,True) or g<=1e-7:
        return q,"not_better"
    return y,"accepted"



def finish(c,q,w,parent):
    if w is q:
        return parent
    v,_,_=apply_tree(c,w,False)
    return v if guard(c,parent,v,True) and v[0]<parent[0]-1.e-7 else parent


def policy(c,q,paths,short_paths,arm,tree):
    strict=sorted(menu(q[2],q[4],c.st,c.topology,*paths),key=lambda a:-a[5])
    incumbent=tree
    if strict:
        w,_=trial(c,q,paths,strict[0])
        incumbent=finish(c,q,w,tree)
    if arm=="control" or len(strict)>=2:
        if len(strict)<2:
            return incumbent,"no_second",len(strict)
        w,reason=trial(c,q,paths,strict[1])
        return finish(c,q,w,incumbent),reason,len(strict)
    partial=relaxed_menu(q[2],q[4],c.st,c.topology,*paths)
    if not partial:
        return incumbent,"no_second",0
    candidate=max(partial,key=lambda a:a[5]*a[9]-a[6]-a[10]*.25*a[9])
    w,reason=bridge_trial(c,q,paths,short_paths,candidate)
    return finish(c,q,w,incumbent),reason,len(partial)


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
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        memo=PathCache()
        data,c,q=base_plan(net,recipes,rank,ck,r,memo)
        q=extend(c,q,14,memo);paths=memo(c,14);short=memo(c,4)
        tree,_,_=apply_tree(c,q,False)
        m=d.build_uc_model(data)
        times={a:[] for a in ("control","bridge")}
        z={}
        for rep in range(5):
            for arm in (("control","bridge") if (i+rep)%2==0 else ("bridge","control")):
                t=perf_counter();z[arm]=policy(c,q,paths,short,arm,tree);times[arm].append(perf_counter()-t)
        rec=dict(r)
        for arm,(state,reason,count) in z.items():
            rec[arm]=dict(validate(data,c,state,m,float(np.median(times[arm][1:]))),reason=reason,count=count)
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,rec["control"]["count"],rec["bridge"]["count"],rec["bridge"]["reason"],
              round(rec["bridge"]["eur"]-rec["control"]["eur"],2),flush=True)
    report=dict(n=len(rows),bridge_reasons=Counter(r["bridge"]["reason"] for r in rows),
                max_audit=max(r[a]["audit"] for r in rows for a in ("control","bridge")))
    for k in ("eur","eur_excl_ens","ens","direct_co2_t","seconds","gross_imports","gross_exports"):
        a=np.array([r["bridge"][k]-r["control"][k] for r in rows])
        report[k]=dict(med=float(np.median(a)),p90=float(np.quantile(a,.9)),
                       lower=int((a< -1e-6).sum()),higher=int((a>1e-6).sum()),total=float(a.sum()))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
