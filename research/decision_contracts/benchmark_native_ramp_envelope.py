"""Pilot multihour ramp shutdowns on the same post-continuation plan."""
import argparse
import logging
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch

from .diagnose_native_ramp_envelope import state,envelope,count,programmed,cover,d,headrooms,T,U,O,EPS
from .benchmark_native_shutdown_ramp_spare import edge_attempt
from .benchmark_native_shutdown_combined_cut import attempt,SL,Q,PQ,DB
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_decoder import WW,SW,WI,SO,TF,TK,V

@njit(cache=True)
def route_deltas(x,f,st,cost,rr,ix,k,a,b,target):
    # The envelope checks the complete final thermal trajectory separately.
    # This kernel checks exact delivery at every off-window hour, not a sum.
    gain=0.
    for h in range(x.shape[2]):
        if a<=h<b:
            continue
        need=x[T,k,h]-target[h]
        if need<=EPS:
            continue
        left=need
        for ri in ix[k]:
            if ri<0 or left<=EPS:
                break
            path=rr[ri];j=int(path[0,0])
            room=max(0.,room_path(f,path,h))
            for source in (O,WW,SW):
                z=min(left,x[source,j,h],room)
                if z<=EPS:
                    continue
                x[source,j,h]-=z
                if source==WW:
                    x[WI,j,h]+=z
                elif source==SW:
                    x[SO,j,h]+=z
                send_path(f,path,h,z)
                gain+=cost[0]*z*(st[k,TF]+(cost[6] if source==O else cost[4]))
                left-=z
                room-=z
        if left>EPS:
            return False,0.
        x[T,k,h]=target[h]
    return True,gain

def long_attempt(c,q,a,rd,rb):
    k,l,h=a
    x,f=q[2],q[4]
    if not np.all(x[U,k,l:h]>.5):
        return q,0.
    ok,target=envelope(x[T,k],x[U,k],c.st[k],l,h)
    if not ok:
        return q,0.
    x,f=x.copy(),f.copy()
    ok,g=route_deltas(x,f,c.st,c.costs,*rd,k,l,h,target)
    if not ok:
        return q,0.
    shaped=(q[0]-g,q[1],x,q[3],f,q[5])
    z,extra,_=attempt(c,shaped,a,rd,rb)
    return (z,g+extra) if extra>EPS else (q,0.)

def long_menu(c,q):
    x,f=q[2],q[4]
    clean=cover.renewable_cover(x,f,c.topology)
    h=headrooms(x,c.st)
    aug=x.copy();aug[O]+=h
    joint=cover.renewable_cover(aug,f,c.topology)-h
    _,offers=count(x,c.st,clean,joint,c.costs[0])
    def merit(z):
        k,l,h,_,off=z
        curtail=np.minimum(x[T,k,l:h],clean[k,l:h]).sum()
        startup=x[V,k,l:h].sum()-(x[U,k,h]-x[V,k,h] if h<x.shape[2] else 0.)
        money=(off+curtail*c.costs[0])*c.st[k,TF]+startup*c.st[k,TK]
        return (-money,k,l,h)
    return [(k,l,h) for k,l,h,_,_ in sorted(offers,key=merit)]

def run(c,q,cap,long):
    if cap==0:
        return q,dict(checks=0,nlong=0,accepted=0)
    menu=programmed(c,q)
    extras=long_menu(c,q) if long else []
    # Keep one ordinary choice whenever there is any, reserving at most
    # one exact probe for a new trajectory under the same four-check ceiling.
    marked=[(a,False) for a in menu]
    if extras:
        marked=marked[:max(0,cap-1)]+[(extras[0],True)]+marked[max(0,cap-1):]
    if not marked:
        return q,dict(checks=0,nlong=0,accepted=0)
    rd,rb=cover.prepare(c,14),cover.prepare(c,8)
    z=q
    n=nlong=accepted=0
    for (k,a,b),extended in marked:
        if n>=cap:
            break
        if not np.all(z[2][U,k,a:b]>.5):
            continue
        z,g=(long_attempt if extended else edge_attempt)(c,z,(k,a,b),rd,rb)
        n+=1
        nlong+=int(extended)
        accepted+=int(extended and g>EPS)
    return z,dict(checks=n,nlong=nlong,accepted=accepted)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        p.add_argument("--"+a,type=Path,required=True)
    opt=p.parse_args()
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
            row=json.loads(dst.read_bytes())
        else:
            data,c,q,cap=state(net,recipes,rank,ck,r)
            m=d.build_uc_model(data)
            row={};ts=[[],[]]
            for j in range(5):
                for arm in ((0,1) if (i+j)%2==0 else (1,0)):
                    t=perf_counter()
                    z,info=run(c,q,cap,arm)
                    ts[arm].append(perf_counter()-t)
                    if j==0:
                        assert np.array_equal(q[2][SL],z[2][SL])
                        assert np.array_equal(q[2][[Q,PQ,DB],:,-1],z[2][[Q,PQ,DB],:,-1])
                        audit=d.audit_physical(data,z,model=m)
                        assert audit<1.e-6
                        row[str(arm)]=dict(d.metrics(c,z,0.),**info,audit=audit)
            for k in (0,1):
                row[str(k)]["seconds"]=median(ts[k][1:])
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,row["1"]["nlong"],row["1"]["accepted"],round(row["1"]["eur"]-row["0"]["eur"]),flush=True)
    rep=dict(n=len(rows),attempted=sum(r["1"]["nlong"] for r in rows),
             accepted=sum(r["1"]["accepted"] for r in rows),max_audit=max(r[k]["audit"] for r in rows for k in ("0","1")))
    for k in ("eur","ens","direct_co2_t","seconds","checks"):
        delta=np.array([r["1"][k]-r["0"][k] for r in rows])
        rep[k]=dict(med=float(np.median(delta)),p90=float(np.quantile(delta,.9)),total=float(sum(delta)),
                    lower=int((delta< -1.e-6).sum()),higher=int((delta>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()