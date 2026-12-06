"""Exact source-availability screen for storage-to-thermal, matched timing."""
from pathlib import Path
import argparse,json,logging
from time import perf_counter
import numpy as np
from numba import njit
import torch
from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_storage_thermal as s
from .benchmark_native_storage_thermal_distill import source
from .benchmark_native_storage_thermal import (
    prepare,thermal_room,room_path,send_path,WW,SW,WI,SO,C,B,Q,BM,P,PD,PQ,PM,BP,BE,BC,BR,PP,PE,PC,PR,T,TF,
)


@njit(cache=True)
def bridge4(q0,f0,st,par,rr,ix,allow,target=None):
    q,f=q0.copy(),f0.copy()
    dt,spill=par[0],par[4]
    gain=0.;moves=0

    # Sufficient exact skip: the bridge never creates any wind or solar spill.
    n,H=q.shape[1:]
    early_possible=np.zeros((n,H),dtype=np.bool_)
    had_source=np.zeros((n,H),dtype=np.bool_)
    for z in range(n):
        if (st[z,BP]<.05 or st[z,BE]<.05) and (st[z,PP]<.05 or st[z,PE]<.05):
            continue
        for ri in ix[z]:
            if ri<0:break
            j=int(rr[ri,0,0])
            for h in range(H-1):
                if q[WW,j,h]>=.05 or q[SW,j,h]>=.05:
                    early_possible[z,h]=True
        for h in range(1,H):
            had_source[z,h]=had_source[z,h-1] or early_possible[z,h-1]

    for late in range(1,q.shape[2]):
        for k in range(len(st)):
            if thermal_room(q,st,k,late)<.05 or (target is not None and not target[k,late]):continue
            for di in ix[k]:
                if di<0 or thermal_room(q,st,k,late)<.05:break
                dest=rr[di]; z=int(dest[0,0])
                if not had_source[z,late] or room_path(f,dest,late)<.05:continue
                for kind in range(2):
                    if kind==0:
                        ch,dis,soc,mode,pi,ei,ci,ri=C,B,Q,BM,BP,BE,BC,BR
                        ec,ed=par[7],par[8]
                    else:
                        ch,dis,soc,mode,pi,ei,ci,ri=P,PD,PQ,PM,PP,PE,PC,PR
                        ec,ed=par[9],par[10]
                    if st[z,pi]<.05 or st[z,ei]<.05:continue
                    if q[ch,z,late]>1.e-9 or (not allow and q[mode,z,late]>.5):continue
                    power,energy,cycle,ret=st[z,pi],st[z,ei],st[z,ci],st[z,ri]
                    for early in range(late-1,-1,-1):
                        end=min(power-q[dis,z,late],thermal_room(q,st,k,late),room_path(f,dest,late))
                        if end<.05:break
                        if not early_possible[z,early]:continue
                        if q[dis,z,early]>1.e-9 or (not allow and q[mode,z,early]<.5):continue
                        ratio=ec*ed*ret**(late-early)
                        if ratio<=0.:continue
                        cap=min(power-q[ch,z,early],end/ratio)
                        for h in range(early,late):
                            cap=min(cap,(energy-q[soc,z,h])/(dt*ec*ret**(h-early)))
                        if cap<.05:continue
                        for ci0 in ix[z]:
                            if ci0<0 or cap<.05:break
                            sr=rr[ci0];j=int(sr[0,0])
                            for si in (WW,SW):
                                x=min(cap,q[si,j,early],room_path(f,sr,early))
                                unit=ratio*st[k,TF]+spill-cycle*(1+ratio)
                                if x<.05 or unit<=0.:continue
                                q[si,j,early]-=x
                                if si==WW:q[WI,j,early]+=x
                                if si==SW:q[SO,j,early]+=x
                                q[ch,z,early]+=x;q[dis,z,late]+=x*ratio
                                q[mode,z,early]=1.;q[mode,z,late]=0.
                                for h in range(early,late):
                                    q[soc,z,h]+=dt*ec*x*ret**(h-early)
                                q[T,k,late]-=ratio*x
                                send_path(f,sr,early,x);send_path(f,dest,late,x*ratio)
                                gain+=dt*x*unit
                                cap-=x;moves+=1
                                if cap<.05:break
    return q,f,gain,moves





def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        p.add_argument("--"+a,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=source(net,recipes,rank,ck,r)
        runs={"old":s.bridge4,"exact_skip":bridge4}
        ts={k:[] for k in runs}
        ans={}
        for rep in range(7):
            names=tuple(runs) if (rep+i)%2==0 else tuple(reversed(runs))
            for name in names:
                t=perf_counter()
                rr,ix=prepare(c,4)
                ans[name]=runs[name](q[2],q[4],c.st,c.costs,rr,ix,True)
                ts[name].append(perf_counter()-t)
        x,f,g,k=ans["old"]; xx,ff,gg,kk=ans["exact_skip"]
        assert k==kk and g==gg and np.array_equal(x,xx) and np.array_equal(f,ff)
        plan=(q[0]-gg,q[1],xx,q[3],ff,q[5])
        check=d.audit_physical(data,plan,model=d.build_uc_model(data))
        rec=dict(r,audit=check,moves=int(k),eur=float(plan[0]),
                 times={a:float(np.median(v[1:])) for a,v in ts.items()})
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print(i+1,rec["times"],flush=True)
        rows.append(rec)
    delta=np.array([r["times"]["exact_skip"]-r["times"]["old"] for r in rows])
    rep={"n":len(rows),"max_audit":max(r["audit"] for r in rows),
         "med_by_arm":{a:float(np.median([r["times"][a] for r in rows])) for a in ("old","exact_skip")},
         "paired_seconds_delta":dict(med=float(np.median(delta)),p90=float(np.quantile(delta,.9)),
                                     wins=int((delta<0).sum()),losses=int((delta>0).sum()))}
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
