"""Offline lower-envelope diagnostic; no MILP labels read by plan constructor."""
import json
from pathlib import Path
from statistics import median
import numpy as np
import torch
from torch import nn
from .benchmark_native_carbon import variant
from .benchmark_native_coordinate import anchor, paths
from .benchmark_native_coordinate_fast import apply as redispatch
from .benchmark_native_decoder import T,U,V,TM,TR,TS,TD,TP,TU
from .benchmark_native_hydro import OUT, move
from .benchmark_native_storage import ROOT

def floor(c,f):
    """Minimum feasible thermal trajectory at these commitments, ignoring nodal balances."""
    u=f[U]
    v=f[V]
    old=np.column_stack((c.st[:,TU],u[:,:-1]))
    shutdown=old-u+v
    up=c.st[:,TR,None]*old+c.st[:,TS,None]*v
    down=c.st[:,TR,None]*u+c.st[:,TD,None]*shutdown
    p=c.st[:,TM,None]*u
    p[:,0]=np.maximum(p[:,0],c.st[:,TP]-down[:,0])
    for t in range(1,p.shape[1]):p[:,t]=np.maximum(p[:,t],p[:,t-1]-down[:,t])
    for t in range(p.shape[1]-2,-1,-1):p[:,t]=np.maximum(p[:,t],p[:,t+1]-up[:,t+1])
    assert np.all(p<=f[T]+1.e-7)
    return p

def main():
    torch.set_num_threads(1)
    cfg=torch.load(ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads((OUT/"cohort.json").read_bytes())["test"]
    plans=[]
    for row in pool:
        d,c,_,b=anchor(net,Path(row["path"]))
        assert d.scenario_id==row["scenario_id"]
        route=paths(c)
        ids=[np.flatnonzero(route[:,1]==i) for i in range(len(c.st))]
        adj=np.full((len(ids),max(map(len,ids))),-1,dtype=np.int64)
        for i,k in enumerate(ids):adj[i,:len(k)]=k
        base=min((redispatch(c,b,route,i)[0] for i in recipes),key=lambda q:q[0])
        base=variant(c,base,route,adj,False)[0]
        base=variant(c,base,route,adj,True)[0]
        f,_,_,_,_=move(base[2],base[4],c.st,c.costs,route,False)
        scale=c.costs[0]
        plans.append(dict(scenario_id=d.scenario_id,actual=float(f[T].sum()*scale),
                          physical_lower=float(floor(c,f).sum()*scale),
                          nameplate_min=float((f[U]*c.st[:,TM,None]).sum()*scale)))
    # These are comparison read-outs only, after all plans and envelopes are frozen.
    for row in plans:
        ref=json.loads((OUT/"refs30"/(row["scenario_id"]+".json")).read_bytes())
        row["incumbent_thermal"]=ref["energy"]["p_thermal"]
    fractions=[max(0.,r["physical_lower"]-r["incumbent_thermal"])/(r["actual"]-r["incumbent_thermal"])
               for r in plans if r["actual"]>r["incumbent_thermal"]+1.e-6]
    results=dict(n=len(plans),median_fraction_forced=median(fractions) if fractions else None,median_physical_floor_minus_milp=median(r["physical_lower"]-r["incumbent_thermal"] for r in plans),
                 median_dispatch_slack=median(r["actual"]-r["physical_lower"] for r in plans),
                 cases_floor_above_milp=sum(r["physical_lower"]>r["incumbent_thermal"]+1.e-6 for r in plans),
                 median_thermal_excess=median(r["actual"]-r["incumbent_thermal"] for r in plans),
                 median_min_excess_ignoring_balance=median(max(0.,r["physical_lower"]-r["incumbent_thermal"]) for r in plans))
    (OUT/"thermal_dispatch_floor.json").write_text(json.dumps(dict(summary=results,rows=plans),indent=2),encoding="utf-8")
    print(json.dumps(results,indent=2))
if __name__=="__main__":main()

