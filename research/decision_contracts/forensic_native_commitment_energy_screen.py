"""Safe cumulative interval bounds for candidate commitments on the native tree."""
import argparse,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch

from .forensic_native_commitment_tree_screen import a,build,CAP,propose,unit_upper,screen
from .benchmark_native_decoder import D,S,W,R,I,L,NC,BP,BE,BI,BR,BL,PP,PE,PI,PR,PL,HC,HE,HI,U,SL

EPS=1.e-5

@njit(cache=True)
def net_storage(st,H,dt,pa,eff,p,e,i,r,last):
    n=len(st)
    out=np.zeros((n,H,H))
    for k in range(n):
        power,energy,start,keep,lastmin=st[k,p],st[k,e],st[k,i],st[k,r],st[k,last]
        if min(power,energy)<=0.:continue
        hi=np.empty(H+1);hi[0]=start
        lo=np.empty(H+1);lo[H]=lastmin
        for t in range(H):
            hi[t+1]=min(energy,keep*hi[t]+pa*power*dt)
        for t in range(H-1,-1,-1):
            lo[t]=max(0.,(lo[t+1]-pa*power*dt)/keep) if keep>0. else 0.
        for l in range(H):
            for r0 in range(l,H):
                # Summing the recurrence drops nonpositive retention losses.
                # Charge consumed cannot yield more net electricity than it used.
                stock=(hi[l]-lo[r0+1])*eff
                if stock<0.:
                    # Negative stock difference implies net charging, but
                    # zero is conservative even with efficiency uncertainty.
                    stock=0.
                out[k,l,r0]=min((r0-l+1)*dt*power,stock)
    return out


@njit(cache=True)
def energy_screen(dyn,st,par,topo,pt,ens):
    n,H=pt.shape
    dt=par[0]
    b=net_storage(st,H,dt,par[7],par[8],BP,BE,BI,BR,BL)
    p=net_storage(st,H,dt,par[9],par[10],PP,PE,PI,PR,PL)
    flows=np.zeros((n,H,H))
    for k in range(n):
        rates=pt[k]+st[k,NC]+dyn[k,:,S]+dyn[k,:,W]+dyn[k,:,R]+ens[k]-dyn[k,:,D]
        water=np.zeros(H+1);water[0]=st[k,HI]
        after=np.zeros(H+1)
        for h in range(H):
            water[h+1]=min(st[k,HE],water[h]+dt*dyn[k,h,I])
            after[H-1-h]=after[H-h]+dt*dyn[k,H-1-h,L]*par[11]
        for l in range(H):
            ek=flow=dd=0.
            for r in range(l,H):
                ek+=dt*rates[r];flow+=dt*dyn[k,r,I];dd+=dt*dyn[k,r,L]
                hh=dt*(r-l+1)*st[k,HC]
                if st[k,HE]>EPS:hh=min(hh,water[l]+flow)
                dr=min(dd,after[r+1])
                flows[k,l,r]=ek+hh+b[k,l,r]+p[k,l,r]+dr
    fail=0;worst=0.;start=-1;end=-1;zone=-1
    for edge in topo:
        z,parent,_,_,cap=edge
        z,parent=int(z),int(parent)
        for l in range(H):
            for r in range(l,H):
                line=cap*(r-l+1)*dt
                top=flows[z,l,r]
                if top<-line-EPS:
                    fail+=1
                    if -line-top>worst:
                        start=l;end=r;zone=z;worst=-line-top
                if parent>=0:flows[parent,l,r]+=min(line,top)
    return fail,worst,start,end,zone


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
        _,c,base,*_=build(net,recipes,rank,ck,r,[],CAP)
        _,cz,q,y,tr=a.d.base(net,it)
        own=base[2][U];ens=base[2][SL]
        def run(u):
            pt,_=unit_upper(c.st,u)
            return energy_screen(c.dyn,c.st,c.costs,c.topology,pt,ens)
        assert run(own)[0]==0,run(own)
        rec={};known=json.loads((opt.known/(uid+".json")).read_bytes())
        for arm in ("clean","storage"):
            target,*_=propose(c,q,y,arm)
            u=a.d.dispatch(c,target)[2][U]
            ts=[]
            for _ in range(4):
                t=perf_counter()
                x=run(u)
                ts.append(perf_counter()-t)
            rec[arm]=dict(energy=x,hourly=screen(c,u,ens,True),ms=median(ts[1:])*1000,
                          final_ens=known[arm]["ens"]-known["control"]["ens"],
                          final_eur=known[arm]["eur"]-known["control"]["eur"])
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(len(rows),[(k,round(v["energy"][1])) for k,v in rec.items()],flush=True)
    summary={}
    for arm in ("clean","storage"):
        r=[x[arm] for x in rows]
        summary[arm]=dict(n=len(r),energy_reject=sum(bool(x["energy"][0]) for x in r),
                          additional=sum(bool(x["energy"][0]) and not bool(x["hourly"][0] or x["hourly"][2]) for x in r),
                          ens_regress=sum(x["final_ens"]>EPS for x in r),
                          energy_with_ens_regress=sum(bool(x["energy"][0]) and x["final_ens"]>EPS for x in r),
                          cost_regress=sum(x["final_eur"]>EPS for x in r),
                          energy_with_cost_regress=sum(bool(x["energy"][0]) and x["final_eur"]>EPS for x in r),
                          median_screen_ms=median(x["ms"] for x in r))
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
