"""Nuclear-to-hydro-to-thermal time bridge, on the frozen learned hybrid."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_coverage_echo as e
from .benchmark_native_decoder import H,HQ,HC,HE,N,NK,T,U,V,SL,TF
from .benchmark_native_nuclear_thermal_tree import apply_tree
from .benchmark_native_export_nuclear import nuclear_headroom
from .benchmark_native_fixed_substitution import down_room
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_water_dr_end_to_end import reroute

m=e.m

@njit(cache=True)
def bridge(q0,f0,st,par,rr,ix):
    q,f=q0.copy(),f0.copy()
    dt=par[0]; n,nt=q[T].shape
    saved=0.; volume=0.; count=0
    for k in np.argsort(st[:,TF])[::-1]:
        for to in range(nt):
            if down_room(q,st,k,to,to+1)<.05:continue
            for ri in ix[k]:
                if ri<0:break
                dest=rr[ri];h=int(dest[0,0])
                if st[h,HE]<.05:continue
                room=min(st[h,HC]-q[H,h,to],down_room(q,st,k,to,to+1),room_path(f,dest,to))
                if room<.05:continue
                for lag in range(1,nt):
                    if room<.05:break
                    for direction in (-1,1):
                        old=to+direction*lag
                        if old<0 or old>=nt:continue
                        cap=min(room,q[H,h,old])
                        if old<to:
                            for t in range(old,to):cap=min(cap,(st[h,HE]-q[HQ,h,t])/dt)
                        else:
                            for t in range(to,old):cap=min(cap,q[HQ,h,t]/dt)
                        if cap<.05:continue
                        for sj in ix[h]:
                            if sj<0 or cap<.05:break
                            route=rr[sj];s=int(route[0,0])
                            margin=st[k,TF]-st[s,NK]
                            if margin<=0:continue
                            x=min(cap,nuclear_headroom(q,st,s,old),room_path(f,route,old))
                            if x<.05:continue
                            q[N,s,old]+=x;q[H,h,old]-=x;q[H,h,to]+=x;q[T,k,to]-=x
                            if old<to:
                                for t in range(old,to):q[HQ,h,t]+=dt*x
                            else:
                                for t in range(to,old):q[HQ,h,t]-=dt*x
                            send_path(f,route,old,x);send_path(f,dest,to,x)
                            saved+=dt*x*margin;volume+=dt*x;count+=1
                            room-=x;cap-=x
    return q,f,saved,volume,count


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cohort","checkpoint","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model()
    rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    cohort=json.loads(opt.cohort.read_bytes())["test"]
    conf=opt.out/"protocol.json"
    frozen=json.dumps(dict(ids=[x["scenario_id"] for x in cohort],
                           code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if conf.exists():assert conf.read_text()==frozen
    else:conf.write_text(frozen)
    rows=[]
    arms=("sequential","sequential_twice","bridge")
    for i,it in enumerate(cohort):
        record=opt.out/(it["scenario_id"]+".json")
        if record.exists():
            rows.append(json.loads(record.read_bytes()));continue
        t0=perf_counter()
        data,c,_,q,_,_=e.replay(net,recipes,rank,ck,dict(file=it["path"],uuid=it["scenario_id"]),[])
        route=m.prepare(c,14)
        qh,*_=reroute(c,q,("thermal",),route)
        qc,*_=reroute(c,q,("cancel_screened","thermal"),route)
        bm=m.a.verify(data,c,qh); cm=m.a.verify(data,c,qc)
        if cm["eur"]<bm["eur"]-1e-6 and cm["direct_co2_t"]<=bm["direct_co2_t"]+1e-6 and np.array_equal(qc[2][SL],qh[2][SL]):
            qh,bm=qc,cm
        p,*_=apply_tree(c,qh,False)
        base=m.a.verify(data,c,p)
        row={"base":dict(base,stage_seconds=0.,moves=0,thermal_mwh=0.,base_seconds=perf_counter()-t0)}
        times={a:[] for a in arms}
        for rep in range(4):
            k=(i+rep)%len(arms)
            for a in arms[k:]+arms[:k]:
                t=perf_counter()
                z=p
                moves=0;volume=0.
                if a!="bridge":
                    for _ in range(1 if a=="sequential" else 2):
                        z,n,v=reroute(c,z,("thermal",),route)
                        moves+=n;volume+=v
                        z,*_=apply_tree(c,z,False)
                else:
                    x,f,g,volume,moves=bridge(p[2],p[4],c.st,c.costs,*route)
                    z=(p[0]-g,p[1],x,p[3],f,p[5])
                assert np.array_equal(z[2][[U,V,SL]],p[2][[U,V,SL]])
                assert np.array_equal(z[2][HQ,:,-1],p[2][HQ,:,-1])
                got=m.a.verify(data,c,z)
                accepted=(got["eur"] < base["eur"]-1e-6 and got["direct_co2_t"]<=base["direct_co2_t"]+1e-6)
                times[a].append(perf_counter()-t)
                row[a]=dict(got if accepted else base,moves=int(moves),thermal_mwh=float(volume),
                            accepted=int(accepted),raw_eur=float(got["eur"]-base["eur"]))
        for a in arms:row[a]["stage_seconds"]=median(times[a][1:])
        tmp=record.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(record)
        rows.append(row)
        print(i+1,[(a,round(row[a]["raw_eur"]),row[a]["moves"]) for a in arms],flush=True)
    report=dict(n=len(rows))
    for a,b in (("sequential","base"),("sequential_twice","base"),("bridge","base"),("bridge","sequential"),("bridge","sequential_twice")):
        report[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","stage_seconds","thermal_mwh"):
            delta=np.array([r[a][k]-r[b][k] for r in rows])
            report[a+"__"+b][k]=dict(med=float(np.median(delta)),p90=float(np.quantile(delta,.9)),
                                         total=float(delta.sum()),lower=int((delta< -1e-6).sum()),higher=int((delta>1e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
