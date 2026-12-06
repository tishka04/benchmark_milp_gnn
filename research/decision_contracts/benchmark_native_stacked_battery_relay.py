"""One exact two-battery relay when a link path opens only between two tied hours."""
import argparse
import logging
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch

from .benchmark_native_stacked_reinvest import make_base
from .benchmark_native_stacked_final_gate import a
from .benchmark_native_shutdown_combined_cut import cover
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_coordinate import tb
from .benchmark_native_decoder import T,O,WW,SW,WI,SO,C,B,Q,BM,BP,BE,BC,BR,TF,SL,PQ,DB

EPS=.05

@njit(cache=True)
def capacity(q,st,z,t0,t1,dt,eta_c,eta_d):
    power,energy,ret=st[z,BP],st[z,BE],st[z,BR]
    if power<EPS or energy<EPS or q[B,z,t0]>1.e-8 or q[C,z,t1]>1.e-8:
        return 0.,0.
    ratio=eta_c*eta_d*ret**(t1-t0)
    if ratio<=1.e-12:
        return 0.,0.
    lim=min(power-q[C,z,t0],(power-q[B,z,t1])/ratio)
    for t in range(t0,t1):
        lim=min(lim,(energy-q[Q,z,t])/(dt*eta_c*ret**(t-t0)))
    return max(0.,lim),ratio

@njit(cache=True)
def offer(x,f,st,cost,rr,ix):
    dt,ec,ed=cost[0],cost[7],cost[8]
    nz,nt=x[T].shape
    best=0.
    choice=np.full(6,-1,dtype=np.int64)
    chosen=rat_a=rat_b=0.
    room=np.empty(nt)
    for sink in range(nz):
        if st[sink,BP]<EPS or st[sink,BE]<EPS:
            continue
        for ri in ix[sink]:
            if ri<0:
                break
            route=rr[ri];donor=int(route[0,0])
            if donor==sink or st[donor,BP]<EPS or st[donor,BE]<EPS:
                continue
            for t in range(nt):
                room[t]=room_path(f,route,t)
            # Charge at the donor, transfer between batteries later,
            # discharge at the sink when the path is again congested.
            for middle in range(1,nt-1):
                if room[middle]<EPS or x[C,donor,middle]>1.e-8 or x[B,sink,middle]>1.e-8:
                    continue
                for late in range(middle+1,nt):
                    if room[late]>=EPS or x[C,sink,late]>1.e-8:
                        continue
                    lo,_=tb(x,st,sink,late)
                    d=max(0.,x[T,sink,late]-lo)
                    if d<EPS:
                        continue
                    cap_b,r_b=capacity(x,st,sink,middle,late,dt,ec,ed)
                    if cap_b<EPS:
                        continue
                    need=min(cap_b,room[middle],d/r_b)
                    if need<EPS:
                        continue
                    for early in range(middle):
                        if room[early]>=EPS or x[B,donor,early]>1.e-8:
                            continue
                        if x[O,donor,early]+x[WW,donor,early]+x[SW,donor,early]<EPS:
                            continue
                        cap_a,r_a=capacity(x,st,donor,early,middle,dt,ec,ed)
                        if cap_a<EPS:
                            continue
                        for src in (O,WW,SW):
                            m=min(cap_a,need/r_a,x[src,donor,early])
                            if m*r_a*r_b<EPS:
                                continue
                            gain=dt*m*((cost[6] if src==O else cost[4])+r_a*r_b*st[sink,TF]-
                                       st[donor,BC]*(1.+r_a)-st[sink,BC]*r_a*(1.+r_b))
                            if gain>best:
                                best=gain;chosen=m;rat_a=r_a;rat_b=r_b
                                choice[0]=ri;choice[1]=donor;choice[2]=sink
                                choice[3]=early;choice[4]=middle;choice[5]=late
                                channel=src
    return best,chosen,rat_a,rat_b,choice,channel if best>0. else -1

def apply(c,q):
    rr,ix=cover.prepare(c,8)
    gain,v,r1,r2,z,src=offer(q[2],q[4],c.st,c.costs,rr,ix)
    if gain<=0.:
        return q,0.
    ri,i,j,s,m,e=z
    x,f=q[2].copy(),q[4].copy()
    x[src,i,s]-=v
    if src==WW:x[WI,i,s]+=v
    if src==SW:x[SO,i,s]+=v
    for node,first,last,k,rate in ((i,s,m,v,r1),(j,m,e,v*r1,r2)):
        x[C,node,first]+=k
        x[B,node,last]+=k*rate
        x[BM,node,first]=1.
        x[BM,node,last]=0.
        for h in range(first,last):
            x[Q,node,h]+=c.costs[0]*c.costs[7]*k*c.st[node,BR]**(h-first)
    send_path(f,rr[ri],m,v*r1)
    x[T,j,e]-=v*r1*r2
    return (q[0]-gain,q[1],x,q[3],f,q[5]),float(v*r1*r2*c.costs[0])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,_,q=make_base(net,recipes,rank,ck,dict(file=r["path"],uuid=r["scenario_id"]))
            base=a.verify(data,c,q)
            tt=[]
            for _ in range(4):
                t=perf_counter();z,delivered=apply(c,q);tt.append(perf_counter()-t)
            assert np.array_equal(q[2][SL],z[2][SL])
            assert np.array_equal(q[2][[Q,PQ,DB],:,-1],z[2][[Q,PQ,DB],:,-1])
            row=dict(before=base,after=a.verify(data,c,z),delivery=delivered,stage=median(tt[1:]))
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,round(row["delivery"],2),round(row["after"]["eur"]-row["before"]["eur"]),flush=True)
    summary=dict(n=len(rows),with_relay=sum(r["delivery"]>0 for r in rows),
                 delivery=sum(r["delivery"] for r in rows),
                 stage_median_ms=1000*median(r["stage"] for r in rows),
                 stage_p90_ms=float(1000*np.quantile([r["stage"] for r in rows],.9)),
                 medians={k:median(r["after"][k]-r["before"][k] for r in rows) for k in ("eur","ens","direct_co2_t")},
                 totals={k:sum(r["after"][k]-r["before"][k] for r in rows) for k in ("eur","ens","direct_co2_t")})
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()