"""Multi-hour hydro bridge for fossil blocks that single-hour ramp moves cannot reach."""
import numpy as np
from numba import njit
from .benchmark_native_water_nuclear_bridge import (
    bridge as point_bridge,nuclear_headroom,down_room,room_path,send_path,
    H,HQ,HC,HE,N,NK,T,TF,
)
from .benchmark_native_decoder import O,WI,WW,SO,SW

@njit(cache=True)
def bridge_block(q0,f0,st,par,rr,ix,width,must_be_blocked):
    q,f=q0.copy(),f0.copy()
    dt=par[0]; n,nt=q[T].shape
    saved=0.; volume=0.; count=0; blocked=0
    for k in np.argsort(st[:,TF])[::-1]:
        for to in range(nt-width+1):
            end=to+width
            if down_room(q,st,k,to,end)<.05:continue
            restrictive=0
            for t in range(to,end):
                if down_room(q,st,k,t,t+1)<.05:restrictive+=1
            if must_be_blocked and restrictive==0:continue
            for ri in ix[k]:
                if ri<0:break
                dest=rr[ri];h=int(dest[0,0])
                if st[h,HE]<.05:continue
                room=down_room(q,st,k,to,end)
                for t in range(to,end):
                    room=min(room,st[h,HC]-q[H,h,t],room_path(f,dest,t))
                if room<.05:continue
                for old in range(nt):
                    if room<.05:break
                    if to<=old<end:continue
                    cap=min(room,q[H,h,old]/width)
                    if cap<.05:continue
                    for t in range(min(old,to),max(old+1,end)-1):
                        coef=(width if t>=old else 0)-max(0,min(width,t-to+1))
                        if coef>0:cap=min(cap,(st[h,HE]-q[HQ,h,t])/(dt*coef))
                        if coef<0:cap=min(cap,q[HQ,h,t]/(-dt*coef))
                    if cap<.05:continue
                    for sj in ix[h]:
                        if sj<0 or min(cap,room)<.05:break
                        src=rr[sj];s=int(src[0,0])
                        for channel in (O,WW,SW,N):
                            if channel==N:
                                quantity=nuclear_headroom(q,st,s,old)
                                price=st[s,NK]
                            else:
                                quantity=q[channel,s,old]
                                price=-(par[6] if channel==O else par[4])
                            margin=st[k,TF]-price
                            if margin<=0:continue
                            x=min(cap,room,quantity/width,room_path(f,src,old)/width)
                            if x<.05:continue
                            y=width*x
                            if channel==N:q[N,s,old]+=y
                            if channel==O:q[O,s,old]-=y
                            if channel==WW:
                                q[WW,s,old]-=y;q[WI,s,old]+=y
                            if channel==SW:
                                q[SW,s,old]-=y;q[SO,s,old]+=y
                            q[H,h,old]-=y;send_path(f,src,old,y)
                            for t in range(to,end):
                                q[H,h,t]+=x;q[T,k,t]-=x
                                send_path(f,dest,t,x)
                            for t in range(min(old,to),max(old+1,end)-1):
                                coef=(width if t>=old else 0)-max(0,min(width,t-to+1))
                                q[HQ,h,t]+=dt*coef*x
                            saved+=dt*y*margin;volume+=dt*y;count+=1
                            if restrictive:blocked+=1
                            cap-=x;room-=x
    return q,f,saved,volume,count,blocked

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
    arms=("bridge","block2","block4","block2_restricted","combined")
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
                if a=="bridge":
                    x,f,g,volume,moves=point_bridge(p[2],p[4],c.st,c.costs,*route)
                    blocked=0
                else:
                    width=4 if a=="block4" else 2
                    if a=="combined":
                        x,f,g,volume,moves=point_bridge(p[2],p[4],c.st,c.costs,*route)
                        x,f,gb,vb,nb,blocked=bridge_block(x,f,c.st,c.costs,*route,2,True)
                        g+=gb;volume+=vb;moves+=nb
                    else:
                        x,f,g,volume,moves,blocked=bridge_block(p[2],p[4],c.st,c.costs,*route,width,a.endswith("restricted"))
                z=(p[0]-g,p[1],x,p[3],f,p[5])
                assert np.array_equal(z[2][[U,V,SL]],p[2][[U,V,SL]])
                assert np.array_equal(z[2][HQ,:,-1],p[2][HQ,:,-1])
                got=m.a.verify(data,c,z)
                accepted=(got["eur"] < base["eur"]-1e-6 and got["direct_co2_t"]<=base["direct_co2_t"]+1e-6)
                times[a].append(perf_counter()-t)
                row[a]=dict(got if accepted else base,moves=int(moves),thermal_mwh=float(volume),
                            blocked=int(blocked),accepted=int(accepted),raw_eur=float(got["eur"]-base["eur"]))
        for a in arms:row[a]["stage_seconds"]=median(times[a][1:])
        tmp=record.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(record)
        rows.append(row)
        print(i+1,[(a,round(row[a]["raw_eur"]),row[a]["moves"]) for a in arms],flush=True)
    report=dict(n=len(rows))
    for a,b in tuple((a,"base") for a in arms)+tuple((a,"bridge") for a in arms[1:]):
        report[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","stage_seconds","thermal_mwh"):
            delta=np.array([r[a][k]-r[b][k] for r in rows])
            report[a+"__"+b][k]=dict(med=float(np.median(delta)),p90=float(np.quantile(delta,.9)),
                                         total=float(delta.sum()),lower=int((delta< -1e-6).sum()),higher=int((delta>1e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
