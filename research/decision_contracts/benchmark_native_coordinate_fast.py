"""Exact coordinate sweep with hourly node envelopes cached across proposals.

The only mutations that can change envelopes within an hour are at the
source and the sink. Bounds are reinitialised for each hour, so inter-hour
ramps are never evaluated from stale neighboring dispatch.
"""
import numpy as np
from numba import njit
from .benchmark_native_coordinate import tb,nb
from .benchmark_native_decoder import T,U,V,N,SO,SW,WI,WW,O,SL,TF,NK

@njit(cache=True)
def sweep(q0,flow0,st,route,params,recipe):
    q=q0.copy();flow=flow0.copy(); saved=0.; cross=0.; ops=0
    nt=q.shape[2]
    bounds=np.empty((q.shape[1],4))
    # Orders differ in trading off current marginal savings vs scarce volume, and time direction.
    priority=recipe%4
    chronology=recipe//4
    for p in range(2):
        rev=(chronology==1 or (chronology==2 and p==1))
        for step in range(nt):
            t=nt-1-step if rev else step
            for node in range(q.shape[1]):
                bounds[node,0],bounds[node,1]=tb(q,st,node,t)
                bounds[node,2],bounds[node,3]=nb(q,st,node,t)
            for _ in range(80):
                best=0.; amount=0.; rate=0.; ix=-1; chosen_src=-1; chosen_sink=-1
                for i in range(len(route)):
                    j,k,l,sg,cap,m,sg2,cap2=route[i]
                    j,k,l,m=int(j),int(k),int(l),int(m)
                    room=1.e12
                    if l>=0:room=min(room,cap-sg*flow[l,t])
                    if m>=0:room=min(room,cap2-sg2*flow[m,t])
                    if room<.05:continue
                    jthi=bounds[j,1]; jnhi=bounds[j,3]
                    ktlo=bounds[k,0]; knlo=bounds[k,2]
                    # Sources: unused surplus, wind/solar revival, cheap thermal/nuclear.
                    savail=(q[O,j,t],q[WW,j,t],q[SW,j,t],jthi-q[T,j,t],jnhi-q[N,j,t])
                    scost=(-params[6],-params[4],-params[4],st[j,TF],st[j,NK])
                    # Sinks: replace thermal/nuclear generation or reduce involuntary slack.
                    kavail=(q[T,k,t]-ktlo,q[N,k,t]-knlo,q[SL,k,t])
                    kcost=(st[k,TF],st[k,NK],params[3])
                    for u in range(5):
                        if savail[u]<.05:continue
                        for v in range(3):
                            if j==k and ((u==3 and v==0) or (u==4 and v==1)): continue
                            dq=min(room,savail[u],kavail[v]); gain=kcost[v]-scost[u]
                            if dq<.05 or gain<=1.e-6:continue
                            merit=gain*dq
                            if priority==1:merit=gain*np.sqrt(dq)
                            if priority==2:merit=gain*(dq**.20)
                            if priority==3:merit=gain*dq*(1.15 if v==2 else 1.)*(1.12 if l<0 else 1.)
                            if merit>best:
                                best=merit;amount=dq;rate=gain;ix=i;chosen_src=u;chosen_sink=v
                if ix<0:break
                j,k,l,sg,cap,m,sg2,cap2=route[ix]
                j,k,l,m=int(j),int(k),int(l),int(m)
                if chosen_src==0:q[O,j,t]-=amount
                elif chosen_src==1:q[WW,j,t]-=amount;q[WI,j,t]+=amount
                elif chosen_src==2:q[SW,j,t]-=amount;q[SO,j,t]+=amount
                elif chosen_src==3:q[T,j,t]+=amount
                else:q[N,j,t]+=amount
                if chosen_sink==0:q[T,k,t]-=amount
                elif chosen_sink==1:q[N,k,t]-=amount
                else:q[SL,k,t]-=amount
                if l>=0:flow[l,t]+=sg*amount;cross+=amount
                if m>=0:flow[m,t]+=sg2*amount
                for node in (j,k):
                    bounds[node,0],bounds[node,1]=tb(q,st,node,t)
                    bounds[node,2],bounds[node,3]=nb(q,st,node,t)
                saved+=rate*amount;ops+=1
    return q,flow,saved,cross,ops

def apply(c,base,route,recipe):
    q,f,save,cross,ops=sweep(base[2],base[4],c.st,route,c.costs,recipe)
    out=(base[0]-save,q[SL].sum()*c.costs[0],q,base[3],f,base[5])
    assert np.array_equal(q[U],base[2][U]) and np.all(q[SL]<=base[2][SL]+1.e-7)
    return out,dict(cross=float(cross*c.costs[0]),moves=int(ops))

def main():
    import json
    from pathlib import Path
    from time import perf_counter
    import torch
    from torch import nn
    from . import benchmark_native_coordinate as ref
    root=Path("research/decision_contracts/results")
    out=root/"native_coordinate_speed"
    out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    cfg=torch.load(root/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(root/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads((root/"native_carbon_v1/cohort.json").read_bytes())
    # Warm initial compilation and cache loading away from measured cases.
    _,c,_,b=ref.anchor(net,Path(pool["dev"][0]["path"]))
    route=ref.paths(c)
    for f in (ref.apply,apply):
        for i in recipes:f(c,b,route,i)
    rows=[]
    for j,r in enumerate(pool["test"]):
        t=perf_counter()
        _,c,_,b=ref.anchor(net,Path(r["path"]))
        route=ref.paths(c)
        prefix=perf_counter()-t
        row=dict(r,prefix_seconds=prefix,ref_seconds=[],fast_seconds=[])
        for rep in range(4):
            q={}
            for name in (("ref","fast") if (j+rep)%2==0 else ("fast","ref")):
                f=ref.apply if name=="ref" else apply
                t=perf_counter()
                q[name]=[f(c,b,route,i) for i in recipes]
                row[name+"_seconds"].append(perf_counter()-t)
            for x,y in zip(q["ref"],q["fast"],strict=True):
                assert x[1]==y[1] and all(np.array_equal(a,b) for a,b in zip(x[0],y[0],strict=True)),r["scenario_id"]
        rows.append(row)
        print(j+1,r["scenario_id"],flush=True)
    def compute(key):return np.array([np.median(r[key+"_seconds"]) for r in rows])
    ref_s,fast_s=compute("ref"),compute("fast")
    prefix=np.array([r["prefix_seconds"] for r in rows])
    timing={k:dict(p50=float(np.quantile(v,.5)),p90=float(np.quantile(v,.9))) for k,v in
            dict(old_sweep=ref_s,new_sweep=fast_s,paired_sweep_gain=ref_s-fast_s,
                 old_end_to_end=ref_s+prefix,new_end_to_end=fast_s+prefix).items()}
    report=dict(summary=timing,rows=rows,bitwise_equal=True)
    (out/"evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(timing,indent=2))

if __name__=="__main__":main()
