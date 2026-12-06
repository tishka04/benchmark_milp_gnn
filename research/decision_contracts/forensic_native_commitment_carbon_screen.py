"""Physical lower bound on fossil emissions needed to serve candidate masks."""
import argparse,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch

from .forensic_native_commitment_tree_screen import a,build,CAP,propose
from .forensic_native_commitment_energy_screen import net_storage
from .benchmark_native_decoder import D,S,W,R,I,L,NC,BP,BE,BI,BR,BL,PP,PE,PI,PR,PL,HC,HE,HI,TM,TR,TP,TU,U,SL
from src.milp.defaults import THERMAL

EPS=1.e-5

@njit(cache=True)
def forced_fuel(dyn,st,par,topo,u,ens):
    H=u.shape[1];n=len(st)
    dt=par[0]
    b=net_storage(st,H,dt,par[7],par[8],BP,BE,BI,BR,BL)
    p=net_storage(st,H,dt,par[9],par[10],PP,PE,PI,PR,PL)
    flows=np.zeros((n,H,H))
    floor=np.zeros((H,H))
    for k in range(n):
        low=np.zeros(H)
        for t in range(H):
            if u[k,t]<.5:continue
            was=st[k,TU] if t==0 else u[k,t-1]
            before=st[k,TP] if t==0 else low[t-1]
            low[t]=max(st[k,TM],before-st[k,TR] if was>.5 else 0.)
        rates=low+st[k,NC]+dyn[k,:,S]+dyn[k,:,W]+dyn[k,:,R]+ens[k]-dyn[k,:,D]
        water=np.zeros(H+1);water[0]=st[k,HI]
        after=np.zeros(H+1)
        for h in range(H):
            water[h+1]=min(st[k,HE],water[h]+dt*dyn[k,h,I])
            after[H-1-h]=after[H-h]+dt*dyn[k,H-1-h,L]*par[11]
        for l in range(H):
            ek=flow=dd=ll=0.
            for r in range(l,H):
                ek+=dt*rates[r];flow+=dt*dyn[k,r,I];dd+=dt*dyn[k,r,L];ll+=dt*low[r]
                hh=dt*(r-l+1)*st[k,HC]
                if st[k,HE]>EPS:hh=min(hh,water[l]+flow)
                dr=min(dd,after[r+1])
                flows[k,l,r]=ek+hh+b[k,l,r]+p[k,l,r]+dr
                floor[l,r]+=ll
    # Positive term is additional fossil generation necessarily needed
    # somewhere in the branch even with every nonfossil resource optimistic.
    for edge in topo:
        z,parent,_,_,cap=edge
        z,parent=int(z),int(parent)
        for l in range(H):
            for r in range(l,H):
                line=cap*(r-l+1)*dt
                top=flows[z,l,r]
                if top<-line:floor[l,r]+=-line-top
                if parent>=0:flows[parent,l,r]+=min(line,max(-line,top))
    # Add lower bounds only on disjoint time intervals; choose the tightest
    # partition. This is purely arithmetic, not a feasible dispatch.
    max_part=np.zeros(H+1)
    for r in range(H):
        for l in range(r+1):
            max_part[r+1]=max(max_part[r+1],max_part[l]+floor[l,r])
    return max_part[-1],np.trace(floor),floor[0,H-1]

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","known","out"):
        arg.add_argument("--"+k,type=Path,required=True)
    opt=arg.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for it in json.loads(opt.cohort.read_bytes())["test"]:
        uid=it["scenario_id"];dst=opt.out/(uid+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        r=dict(file=it["path"],uuid=uid)
        data,c,base,bm,*_=build(net,recipes,rank,ck,r,[],CAP)
        _,cz,q,y,tr=a.d.base(net,it)
        own=base[2][U];ens=base[2][SL]
        def run(u):
            x=forced_fuel(c.dyn,c.st,c.costs,c.topology,u,ens)
            return tuple(float(t)*THERMAL.emission_rate_t_per_mwh for t in x)
        actual=a.verify(data,c,base)["direct_co2_t"]
        assert max(run(own))<=actual+EPS,(run(own),actual)
        rec={};known=json.loads((opt.known/(uid+".json")).read_bytes())
        for arm in ("clean","storage"):
            target,*_=propose(c,q,y,arm)
            u=a.d.dispatch(c,target)[2][U]
            ts=[]
            for _ in range(4):
                t=perf_counter();x=run(u)
                ts.append(perf_counter()-t)
            rec[arm]=dict(lower=x,limit=actual,excess=x[0]-actual,ms=median(ts[1:])*1000,
                          final_ens=known[arm]["ens"]-known["control"]["ens"],
                          final_eur=known[arm]["eur"]-known["control"]["eur"])
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(len(rows),[(k,round(v["excess"])) for k,v in rec.items()],flush=True)
    summary={}
    for arm in ("clean","storage"):
        r=[x[arm] for x in rows]
        summary[arm]=dict(n=len(r),reject=sum(x["excess"]>EPS for x in r),
                          ens_regress=sum(x["final_ens"]>EPS for x in r),
                          ens_regress_reject=sum(x["final_ens"]>EPS and x["excess"]>EPS for x in r),
                          median_margin=median(x["excess"] for x in r),
                          median_screen_ms=median(x["ms"] for x in r))
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
