"""Use otherwise-curtailed renewables for a later export, after thermal substitution."""
from pathlib import Path
import argparse,json,logging
from time import perf_counter
import numpy as np
from numba import njit
import torch
from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_storage_thermal_skip as s
from .benchmark_native_storage_thermal_distill import source
from .benchmark_native_overgen_export import export_surplus
from .benchmark_native_storage_thermal import (
    prepare,room_path,send_path,WW,SW,WI,SO,C,B,Q,BM,P,PD,PQ,PM,BP,BE,BC,BR,PP,PE,PC,PR,
)


@njit(cache=True)
def shift_export(q0,f0,m0,st,par,rr,ix,k):
    q,f,m=q0.copy(),f0.copy(),m0.copy()
    dt,spill,price,market_cap=par[0],par[4],par[2],par[12]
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
        if m[0,late]>1.e-9:continue
        if (market_cap-m[1,late])<.05:continue
        for di in ix[k]:
            if di<0 or (market_cap-m[1,late])<.05:break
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
                if q[ch,z,late]>1.e-9:continue
                power,energy,cycle,ret=st[z,pi],st[z,ei],st[z,ci],st[z,ri]
                for early in range(late-1,-1,-1):
                    end=min(power-q[dis,z,late],(market_cap-m[1,late]),room_path(f,dest,late))
                    if end<.05:break
                    if not early_possible[z,early]:continue
                    if q[dis,z,early]>1.e-9:continue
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
                            unit=ratio*(-price)+spill-cycle*(1+ratio)
                            if x<.05 or unit<=0.:continue
                            q[si,j,early]-=x
                            if si==WW:q[WI,j,early]+=x
                            if si==SW:q[SO,j,early]+=x
                            q[ch,z,early]+=x;q[dis,z,late]+=x*ratio
                            q[mode,z,early]=1.;q[mode,z,late]=0.
                            for h in range(early,late):
                                q[soc,z,h]+=dt*ec*x*ret**(h-early)
                            m[1,late]+=ratio*x; m[2,late]=0.
                            send_path(f,sr,early,x);send_path(f,dest,late,x*ratio)
                            gain+=dt*x*unit
                            cap-=x;moves+=1
                            if cap<.05:break
    return q,f,m,gain,moves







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
        rr,ix=prepare(c,4)
        x,f,g,_=s.bridge4(q[2],q[4],c.st,c.costs,rr,ix,True)
        q=(q[0]-g,q[1],x,q[3],f,q[5])
        model=d.build_uc_model(data)
        rec=dict(r)
        rec["thermal"]=dict(d.metrics(c,q,0.),moves=0,audit=d.audit_physical(data,q,model=model))
        root=int(c.topology[-1,0])
        assert c.topology[-1,1]<0
        names=("direct","direct_and_shift") if i%2==0 else ("direct_and_shift","direct")
        for arm in names:
            times=[]
            for _ in range(4):
                t=perf_counter()
                x,f,m,g,k=export_surplus(q[2],q[4],q[5],c.topology,c.costs,True)
                g*=c.costs[0]
                nk=0
                if arm=="direct_and_shift":
                    rr,ix=prepare(c,4)
                    x,f,m,added,nk=shift_export(x,f,m,c.st,c.costs,rr,ix,root)
                    g+=added
                plan=(q[0]-g,q[1],x,q[3],f,m)
                times.append(perf_counter()-t)
            rec[arm]=dict(d.metrics(c,plan,float(np.median(times[1:]))),moves=int(k),shift_moves=int(nk),
                          audit=d.audit_physical(data,plan,model=model))
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print(i+1,[(a,rec[a]["shift_moves"],round(rec[a]["eur"]-rec["thermal"]["eur"])) for a in names],flush=True)
        rows.append(rec)
    rep={"n":len(rows),"max_audit":max(r[a]["audit"] for r in rows for a in ("thermal","direct","direct_and_shift"))}
    for a,b in (("direct","thermal"),("direct_and_shift","direct")):
        ab=rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_exports"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            ab[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                       wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
