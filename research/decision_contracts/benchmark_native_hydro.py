"""Service-first hydro redispatch by conserving water, with a drawdown sensitivity."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from torch import nn
from .benchmark_native_carbon import OUT as CARBON, variant, dist
from .benchmark_native_coordinate import anchor, paths, tb
from .benchmark_native_coordinate_cohort import make
from .benchmark_native_coordinate_fast import apply as redispatch
from .benchmark_native_decoder import H, HS, HQ, HC, HE, T, TF, SL, U, N, WI, SO, O, DS, C, B, P, PD
from .benchmark_native_service import audit_physical
from .benchmark_native_storage import ROOT, OUT as STORAGE, metrics, route_room, send

OUT=ROOT/"native_hydro_v1"

@njit(cache=True)
def move(q0, f0, st, par, route, allow_drawdown):
    q,f=q0.copy(),f0.copy()
    dt,voll,spill_cost=par[0],par[3],par[5]
    nt=q.shape[2]
    saved=0.
    spill_water=0.
    draw_water=0.
    # Prioritise all shortage hours before offering any water to thermal replacement.
    for use_thermal in (False,True):
        for t in range(nt):
            for i in range(len(route)):
                z,k=int(route[i,0]),int(route[i,1])
                if st[z,HE] <= 1e-6:
                    continue
                reward=st[k,TF] if use_thermal else voll
                if use_thermal:
                    lo,_=tb(q,st,k,t)
                    sink=q[T,k,t]-lo
                else:
                    sink=q[SL,k,t]
                cap=min(st[z,HC]-q[H,z,t],sink,route_room(f,route[i],t))
                if cap < .05 or reward<=0.:
                    continue
                for rank in range(nt+1):
                    # Prefer same-hour spill; then nearest earlier and later spill.
                    if rank == 0:
                        t2=t
                    elif rank == nt:
                        if not allow_drawdown:
                            break
                        t2=-1
                    elif rank<=t:
                        t2=t-rank
                    else:
                        t2=rank
                    room=cap
                    if t2<0:
                        for h in range(t,nt):
                            room=min(room,q[HQ,z,h]/dt)
                    else:
                        room=min(room,q[HS,z,t2])
                        if t2<t:
                            for h in range(t2,t):
                                room=min(room,(st[z,HE]-q[HQ,z,h])/dt)
                        elif t2>t:
                            for h in range(t,t2):
                                room=min(room,q[HQ,z,h]/dt)
                    if room<.05:
                        continue
                    q[H,z,t]+=room
                    if use_thermal:
                        q[T,k,t]-=room
                    else:
                        q[SL,k,t]=max(0.,q[SL,k,t]-room)
                    send(f,route[i],t,room)
                    saved+=dt*room*reward
                    if t2<0:
                        for h in range(t,nt):
                            q[HQ,z,h]-=dt*room
                        draw_water+=dt*room
                    else:
                        q[HS,z,t2]-=room
                        if t2<t:
                            for h in range(t2,t):
                                q[HQ,z,h]+=dt*room
                        elif t2>t:
                            for h in range(t,t2):
                                q[HQ,z,h]-=dt*room
                        spill_water+=dt*room
                        saved+=dt*room*spill_cost
                    cap-=room
                    if cap<.05:
                        break
    return q,f,saved,spill_water,draw_water

def freeze():
    p=json.loads((STORAGE/"cohort.json").read_bytes())
    q=json.loads((CARBON/"cohort.json").read_bytes())
    b=json.loads((ROOT/"native_border_v1/cohort.json").read_bytes())
    seen=p["dev"]+p["test"]+q["test"]+b["test"]
    c=make(exclude={r["scenario_id"] for r in seen},namespace="native-hydro-v1:")
    c["dev"]=q["test"]
    (OUT/"cohort.json").write_text(json.dumps(c,indent=2),encoding="utf-8")

def generation(c,q):
    f=q[2]
    return {name:float(f[i].sum()*c.costs[0]) for name,i in
            (("p_thermal",T),("p_nuclear",N),("p_wind",WI),("p_solar",SO),("h_release",H),
             ("h_spill",HS),("overgen_spill",O),("dr_shed",DS),("b_charge",C),("b_discharge",B),
             ("pumped_charge",P),("pumped_discharge",PD))}

def run(row,net,recipes,audit=True,reverse=False):
    t0=perf_counter()
    d,c,_,b=anchor(net,Path(row["path"]))
    assert d.scenario_id==row["scenario_id"]
    route=paths(c)
    ids=[np.flatnonzero(route[:,1]==i) for i in range(len(c.st))]
    adj=np.full((len(ids),max(map(len,ids))),-1,dtype=np.int64)
    for i,ii in enumerate(ids):adj[i,:len(ii)]=ii
    initial=min((redispatch(c,b,route,i)[0] for i in recipes),key=lambda q:q[0])
    service=variant(c,initial,route,adj,False)[0]
    base=variant(c,service,route,adj,True)[0]
    duration=perf_counter()-t0
    data=dict(row,control=metrics(c,base,duration))
    data["control"]["energy"]=generation(c,base)
    data["control"]["hydro_final_mwh"]=float(base[2][HQ,:,-1].sum())
    arms=(("same_water",False),("drawdown",True))
    for arm,allowed in (arms[::-1] if reverse else arms):
        t0=perf_counter()
        q,f,s,water,draw=move(base[2],base[4],c.st,c.costs,route,allowed)
        elapsed=perf_counter()-t0
        assert np.all(q[SL]<=base[2][SL]+1e-7) and np.array_equal(q[U],base[2][U])
        np.testing.assert_allclose(q[HQ,:,-1].sum()+draw,base[2][HQ,:,-1].sum(),atol=1.e-6,rtol=0.)
        new=(base[0]-s,q[SL].sum()*c.costs[0],q,base[3],f,base[5])
        data[arm]=dict(metrics(c,new,duration+elapsed),energy=generation(c,new),hydro_final_mwh=float(q[HQ,:,-1].sum()),
                       spilled_water_reused_mwh=float(water), extra_water_mwh=float(draw),
                       added_seconds=elapsed,audit=audit_physical(d,new) if audit else None)
    if audit: data["control"]["audit"]=audit_physical(d,base)
    return data

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("phase",choices=("freeze","dev","test"))
    a.add_argument("--limit",type=int)
    args=a.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if not (OUT/"cohort.json").exists():freeze()
    if args.phase=="freeze":return
    torch.set_num_threads(1)
    cfg=torch.load(ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads((OUT/"cohort.json").read_bytes())
    run(pool["dev"][0],net,recipes,False)
    rows=[]
    for i,r in enumerate(pool[args.phase][:args.limit]):
        val=run(r,net,recipes,reverse=i%2==1)
        rows.append(val)
        print(i+1,r["scenario_id"],*(round(val[k]["ens"],1) for k in ("control","same_water","drawdown")),flush=True)
    keys=("eur","eur_excl_ens","ens","direct_co2_t","seconds","hydro_final_mwh")
    arms=("control","same_water","drawdown")
    out=dict(n=len(rows),arms={k:{v:dist([r[k][v] for r in rows]) for v in keys} for k in arms},paired={})
    for k in arms[1:]:
        out["paired"][k]={v:dist([r[k][v]-r["control"][v] for r in rows]) for v in keys}
        out["paired"][k]["wins_ens"]=sum(r[k]["ens"]<r["control"]["ens"]-1e-7 for r in rows)
        out["paired"][k]["wins_co2"]=sum(r[k]["direct_co2_t"]<r["control"]["direct_co2_t"]-1e-7 for r in rows)
        out["paired"][k]["max_violation"]=max(r[k]["audit"] for r in rows)
    (OUT/(args.phase+("_smoke" if args.limit else "")+".json")).write_text(json.dumps(dict(summary=out,rows=rows),indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2),flush=True)

if __name__=="__main__":main()

