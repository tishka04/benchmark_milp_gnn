"""Audit all shortlisted shutdowns once to create solver-free relative costs."""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
from numba import njit
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_commit_route import room_path
from .benchmark_native_coordinate import tb
from .benchmark_native_decoder import T,U,V,TR,TS,TD,TM,TP,TU,TF,TK,NC,NK,WW,SW,O
from .benchmark_native_export_nuclear import nuclear_headroom
from .benchmark_native_reinvest_service import base_plan,extend
from .benchmark_native_topology_cache import PathCache


from .benchmark_native_prior_hour_shutdown import trial
from .benchmark_native_nuclear_thermal_tree import apply_tree
from .benchmark_native_continue_shutdown import validate
from .benchmark_native_signal_portfolio import guard
from .screen_native_prior_hour_shutdown import clean_cover


@njit(cache=True)
def menu(x,f,st,topo,rr,ix):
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
                if not np.all(cover[k,a:b]>=p-1e-8):continue
                if st[k,TF]*p.sum()<=st[k,TK]*(x[U,k,b]-x[V,k,b] if b<nt else 0.):
                    continue
                cover_ok+=1
                vol=p.sum()
                start=st[k,TK]*(x[U,k,b]-x[V,k,b] if b<nt else 0.)
                cmin=np.min(cover[k,a:b]-p)
                cavg=np.mean(cover[k,a:b]-p)
                actions.append((float(k),float(a),float(b),float(donor),need,
                                vol,start,cmin,cavg,st[k,TF]))
    return actions


def summarize_candidate(c,q,paths,action,ctl,model,data):
    w,reason=trial(c,q,paths,action)
    if w is q:
        return 0.,0.,reason
    v,_,_=apply_tree(c,w,False)
    if not guard(c,ctl,v,True) or v[0]>=ctl[0]-1.e-7:
        return 0.,0.,"fallback"
    z=validate(data,c,v,model,0.)
    return max(0.,ctl[0]-z["eur"]),z["direct_co2_t"],reason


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
        q=extend(c,q,14,memo);paths=memo(c,14)
        ctl,_,_=apply_tree(c,q,False)
        model=d.build_uc_model(data)
        before=validate(data,c,ctl,model,0.)
        rows0=[]
        for a in menu(q[2],q[4],c.st,c.topology,*paths):
            gain,co2,reason=summarize_candidate(c,q,paths,a,ctl,model,data)
            k,beg,end,src,need,vol,start,cmin,cavg,cost=a
            nk=c.st[c.st[:,NC]>0.,NK]
            nz,nt=q[2][T].shape
            rate=cost-float(nk.max()) if len(nk) else cost
            # Only pre-verification features; order is the screen's natural order.
            feats=[vol,need/max(1.,vol),float(end-beg),float(beg/nt),
                   cmin/max(1.,vol),cavg/max(1.,vol),start,rate]
            rows0.append(dict(action=list(a[:5]),features=feats,volume=vol,
                              margin_score=vol*rate-start,cost_gain=gain,
                              co2_gain=before["direct_co2_t"]-co2 if gain>0. else 0.,
                              reason=reason))
        row=dict(r,rows=rows0)
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,len(rows0),round(max((x["cost_gain"] for x in rows0),default=0.)),flush=True)
    (opt.out/"label_rows.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
