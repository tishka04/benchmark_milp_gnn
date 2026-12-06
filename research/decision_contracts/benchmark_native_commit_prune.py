"""Solver-free conservative thermal on-block pruning for native schedules."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
import torch
from torch import nn

from .benchmark_native_carbon import variant, dist
from .benchmark_native_coordinate import anchor, paths
from .benchmark_native_coordinate_fast import apply as redispatch
from .benchmark_native_decoder import T,U,V,SO,SW,WI,WW,O,SL,TF,TK,TS,TD,TP,TU
from .benchmark_native_dr import apply as demand_move
from .benchmark_native_hydro import move as hydro_move
from .benchmark_native_service import audit_physical
from .benchmark_native_storage import ROOT, metrics, route_room, send

BUDGET = 128

@njit(cache=True)
def attempt(q,f,k,a,b,st,par,route,incoming):
    """Remove [a,b), transactionally. Existing flows, output outside and ENS stay fixed unless explicitly rebalanced."""
    if a>=b or not np.all(q[U,k,a:b] > .5):
        return False,0.
    uprev=st[k,TU] if a==0 else q[U,k,a-1]
    pprev=st[k,TP] if a==0 else q[T,k,a-1]
    if pprev > st[k,TD]*uprev+1.e-8:
        return False,0.
    if b<q.shape[2] and q[T,k,b] > st[k,TS]*q[U,k,b]+1.e-8:
        return False,0.
    # A moved startup at b may cost money; compare actual net objective.
    delta=-st[k,TK]*q[V,k,a:b].sum()
    if b<q.shape[2]:
        delta+=st[k,TK]*(q[U,k,b]-q[V,k,b])
    for h in range(a,b):
        left=q[T,k,h]
        delta-=st[k,TF]*left
        for ri in incoming[k]:
            if ri<0 or left<=1.e-8:
                break
            rr=route[ri]
            j=int(rr[0])
            over,cw,cs=q[O,j,h],q[WW,j,h],q[SW,j,h]
            x=min(left,over+cw+cs,max(0.,route_room(f,rr,h)))
            if x<=1.e-10:
                continue
            o=min(x,over)
            w=min(x-o,cw)
            s=min(cs,max(0.,x-o-w))
            x=o+w+s
            q[O,j,h]-=o
            q[WW,j,h]-=w
            q[WI,j,h]+=w
            q[SW,j,h]-=s
            q[SO,j,h]+=s
            send(f,rr,h,x)
            delta-=o*par[6]+(w+s)*par[4]
            left-=x
        if left>1.e-8:
            return False,0.
        q[T,k,h]=0.
        q[U,k,h]=0.
        q[V,k,h]=0.
    if b<q.shape[2]:
        q[V,k,b]=q[U,k,b]
    return delta < -1.e-7,delta

def candidate_list(c,q,edges,check_boundary=True):
    cand=set()
    for k in range(q.shape[1]):
        on=q[U,k]>.5
        a=np.flatnonzero(on & ~np.r_[False,on[:-1]])
        b=np.flatnonzero(on & ~np.r_[on[1:],False])+1
        for l,r in zip(a,b):
            cand.add((k,l,r))
            if edges:
                for n in range(1,min(4,r-l-1)+1):
                    cand.add((k,l,l+n))
                    cand.add((k,r-n,r))
    # Filter immutable boundary ramp violations before allocating the candidate budget.
    def ok(kr):
        k,l,r=kr
        prev=c.st[k,TP] if l==0 else q[T,k,l-1]
        onprev=c.st[k,TU] if l==0 else q[U,k,l-1]
        return prev<=c.st[k,TD]*onprev+1.e-8 and (r==q.shape[2] or q[T,k,r]<=c.st[k,TS]*q[U,k,r]+1.e-8)
    def score(kr):
        k,l,r=kr
        # Ranking depends only on the proposed plan and known fuel costs.
        return -(c.st[k,TF]*q[T,k,l:r].sum()),k,l,r
    return sorted(filter(ok,cand) if check_boundary else cand,key=score)

def prune(c,base,route,incoming,edges):
    q,f=base[2],base[4]
    candidates=candidate_list(c,q,edges)
    saving, accepted=0.,0
    for k,a,b in candidates[:BUDGET]:
        trial,flow=q.copy(),f.copy()
        ok,delta=attempt(trial,flow,k,a,b,c.st,c.costs,route,incoming)
        if ok:
            q,f=trial,flow
            saving-=delta
            accepted+=1
    assert np.array_equal(q[SL],base[2][SL])
    return (base[0]-saving,base[1],q,base[3],f,base[5]),dict(accepted=accepted,eligible=len(candidates))

def main(additional=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit",type=int,default=6)
    parser.add_argument("--cohort",type=Path,default=ROOT/"native_ramp_v1/cohort.json")
    parser.add_argument("--phase",choices=("dev","test"),default="dev")
    parser.add_argument("--output",type=Path,default=ROOT/"native_commit_prune_v1/dev.json")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--components",action="store_true",help="offline attribution; use a distinct output")
    args=parser.parse_args()
    methods={a:(lambda c,b,r,i,edge=(a=="edges"):prune(c,b,r,i,edge)) for a in ("whole","edges")}
    if additional:
        methods.update(additional)
    cohort=json.loads(args.cohort.read_bytes())
    torch.set_num_threads(1)
    cfg=torch.load(ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"])
    net.eval()
    recipes=torch.load(ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]

    def evaluate(row,audit,reverse):
        start=perf_counter()
        d,c,_,b=anchor(net,Path(row["path"]))
        assert d.scenario_id==row["scenario_id"]
        route=paths(c)
        ids=[np.flatnonzero(route[:,1]==i) for i in range(len(c.st))]
        incoming=np.full((len(ids),max(map(len,ids))),-1,dtype=np.int64)
        # Fill local paths first, then paths of one or two links.
        for i,k in enumerate(ids):
            order=np.argsort(np.where(route[k,2]<0,0,np.where(route[k,5]<0,1,2)),kind="stable")
            incoming[i,:len(k)]=k[order]
        base=min((redispatch(c,b,route,i)[0] for i in recipes),key=lambda q:q[0])
        base=variant(c,base,route,incoming,False)[0]
        base=variant(c,base,route,incoming,True)[0]
        f,flow,s,_,_=hydro_move(base[2],base[4],c.st,c.costs,route,False)
        base=(base[0]-s,f[SL].sum()*c.costs[0],f,base[3],flow,base[5])
        base=demand_move(c,base,route,incoming)[0]
        before=perf_counter()-start
        out=dict(row,control=metrics(c,base,before))
        if audit:
            from src.milp.model import build_uc_model
            model=build_uc_model(d)
            out["control"]["audit"]=audit_physical(d,base,model=model)
            if args.components:
                from .native_objective_components import objective_components
                out["control"]["components"]=objective_components(model)
        arms=tuple(methods)
        for arm in (arms[::-1] if reverse else arms):
            start=perf_counter()
            q,stat=methods[arm](c,base,route,incoming)
            elapsed=before+perf_counter()-start
            out[arm]=dict(metrics(c,q,elapsed),**stat)
            if audit:
                out[arm]["audit"]=audit_physical(d,q,model=model)
                if args.components:
                    out[arm]["components"]=objective_components(model)
        return out

    evaluate(cohort["dev"][0],False,False)
    rows=[]
    progress=args.output.with_suffix(".progress")
    if args.resume:progress.mkdir(exist_ok=True,parents=True)
    for i,r in enumerate(cohort[args.phase][:args.limit or None]):
        rec=progress/(r["scenario_id"]+".json")
        if args.resume and rec.exists():
            row=json.loads(rec.read_bytes())
            assert row["scenario_id"]==r["scenario_id"] and all(a in row for a in methods)
            assert not args.components or all("components" in row[a] for a in ("control",*methods))
        else:
            row=evaluate(r,True,bool(i%2))
            if args.resume:
                tmp=rec.with_suffix(".tmp")
                tmp.write_text(json.dumps(row),"utf-8")
                tmp.replace(rec)
        rows.append(row)
        print(i+1,r["scenario_id"],[(a,row[a]["eligible"],row[a]["accepted"],round(row[a]["eur"]-row["control"]["eur"])) for a in methods],flush=True)
    keys=("eur","eur_excl_ens","ens","direct_co2_t","seconds")
    arms=("control",*methods)
    out=dict(n=len(rows),arms={a:{v:dist([r[a][v] for r in rows]) for v in keys} for a in arms},paired={})
    for arm in arms[1:]:
        out["paired"][arm]={v:dist([r[arm][v]-r["control"][v] for r in rows]) for v in keys}
        out["paired"][arm]["wins_cost"]=sum(r[arm]["eur"]<r["control"]["eur"]-1.e-5 for r in rows)
        out["paired"][arm]["max_violation"]=max(r[arm]["audit"] for r in rows)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(dict(summary=out,rows=rows),indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2),flush=True)

if __name__=="__main__":
    main()

