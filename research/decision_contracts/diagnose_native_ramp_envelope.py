"""Count physically promising multi-hour ramp-shaped outage windows."""
import argparse
import logging
import json
from pathlib import Path
import numpy as np
from numba import njit
import torch

from .benchmark_native_shutdown_ramp_distill import state
from .benchmark_native_shutdown_ramp_programmed import programmed
from .benchmark_native_shutdown_combined_cut import cover,d,headrooms,T,U,TD,TS,TP,TU,O
from .benchmark_native_decoder import TR,TM

EPS=1.e-8

@njit(cache=True)
def envelope(p,on,st,a,b):
    m=p.copy()
    u=on.copy()
    u[a:b]=0.
    m[a:b]=0.
    down=np.empty(len(p))
    up=np.empty(len(p))
    prev=st[TU]
    for h in range(len(p)):
        up[h]=st[TR]*prev+st[TS]*max(0.,u[h]-prev)
        down[h]=st[TR]*u[h]+st[TD]*max(0.,prev-u[h])
        prev=u[h]
    past=st[TP]
    for h in range(len(p)):
        m[h]=min(m[h],past+up[h])
        past=m[h]
    for h in range(len(p)-1,0,-1):
        m[h-1]=min(m[h-1],m[h]+down[h])
    if st[TP]-m[0]>down[0]+EPS:
        return False,m
    for h in range(len(p)):
        if m[h]<u[h]*st[TM]-EPS:
            return False,m
    return True,m

@njit(cache=True)
def count(x,st,clean,joint,dt):
    p=x[T]; u=x[U]; nz,nt=p.shape
    stats=np.zeros(8,np.int64)
    physical=[]
    for k in range(nz):
        for a in range(nt):
            if a==0 and st[k,TP]>st[k,TD]*st[k,TU]+EPS:
                continue
            whole=available=0.
            for b in range(a+1,nt+1):
                h=b-1
                if u[k,h]<.5 or p[k,h]>joint[k,h]+EPS:
                    break
                whole+=p[k,h]
                available+=min(p[k,h],clean[k,h])
                if whole<.05 or available<.2*whole:
                    continue
                stats[0]+=1
                ok,m=envelope(p[k],u[k],st[k],a,b)
                if not ok:
                    stats[1]+=1
                    continue
                dx=(p[k]-m)
                left=right=extra=0
                covered=True; tot=0.
                for t in range(nt):
                    if a<=t<b or dx[t]<=EPS:
                        continue
                    tot+=dt*dx[t]
                    covered=covered and dx[t]<=clean[k,t]+EPS
                    if t<a-1:
                        left+=1
                    if t>b:
                        right+=1
                extra=left+right
                if not extra:
                    continue
                stats[2]+=1
                stats[3]+=int(left>0)
                stats[4]+=int(right>0)
                if covered:
                    stats[5]+=1
                    stats[6]+=int(left>0)
                    stats[7]+=int(right>0)
                    physical.append((k,a,b,extra,tot))
    return stats,physical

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
            _,c,q,cap=state(net,recipes,rank,ck,r)
            x,f=q[2],q[4]
            clean=cover.renewable_cover(x,f,c.topology)
            head=headrooms(x,c.st)
            aug=x.copy();aug[O]+=head
            joint=cover.renewable_cover(aug,f,c.topology)-head
            counts,potential=count(x,c.st,clean,joint,c.costs[0])
            assert not set((k,a,b) for k,a,b,*_ in potential).intersection(programmed(c,q))
            row=dict(counts=counts.tolist(),potential=potential,spare_checks=cap)
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,row["counts"],row["spare_checks"],flush=True)
    names=("screened","target_impossible","needs_nonadjacent","nonadjacent_left",
           "nonadjacent_right","conditional_offer","offer_left","offer_right")
    counts=np.asarray([r["counts"] for r in rows]).sum(0)
    offers=[a for r in rows for a in r["potential"]]
    report=dict(n=len(rows),**{k:int(v) for k,v in zip(names,counts)},
                offer_grids=sum(bool(r["potential"]) for r in rows),
                offer_grids_with_spare_checks=sum(bool(r["potential"]) and r["spare_checks"]>0 for r in rows),
                off_window_med_mwh=float(np.median([a[-1] for a in offers])) if offers else None,
                nonadjacent_hour_max=max((a[-2] for a in offers),default=0))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()