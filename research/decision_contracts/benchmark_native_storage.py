"""Native, solver-free time-shifting of otherwise spilled energy to unmet load."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from torch import nn
from .benchmark_native_coordinate import anchor, paths, apply, tb
from .benchmark_native_coordinate_cohort import make
from .benchmark_native_decoder import (
    T, SL, O, WI, WW, SO, SW, C, B, Q, BM, P, PD, PQ, PM,
    BP, BE, BC, BR, PP, PE, PC, PR, TF,
)
from .benchmark_native_service import audit_physical, as_plan
from src.milp.defaults import THERMAL

ROOT = Path("research/decision_contracts/results")
OLD = ROOT / "native_coordinate_v1"
OUT = ROOT / "native_storage_v1"

@njit(cache=True)
def route_room(flow, route, t):
    _, _, l, s, cp, m, ss, cpp = route
    room = 1.e12
    if l >= 0:
        room = min(room, cp-s*flow[int(l), t])
    if m >= 0:
        room = min(room, cpp-ss*flow[int(m), t])
    return room

@njit(cache=True)
def send(flow, route, t, x):
    _, _, l, s, _, m, ss, _ = route
    if l >= 0:
        flow[int(l), t] += s*x
    if m >= 0:
        flow[int(m), t] += ss*x

@njit(cache=True)
def sink_room(q,st,k,t,thermal):
    if thermal:
        lo,_ = tb(q,st,k,t)
        return q[T,k,t]-lo
    return q[SL,k,t]

@njit(cache=True)
def shift(q0, flow0, st, par, route, neighbors, allow_switch, thermal=False):
    q, flow = q0.copy(), flow0.copy()
    dt, voll, spill, over = par[0], par[3], par[4], par[6]
    nt = q.shape[2]
    saved = 0.
    moves = 0
    for late in range(1, nt):
        for di in range(len(route)):
            z, k = int(route[di,0]), int(route[di,1])
            if sink_room(q,st,k,late,thermal) < .05 or route_room(flow, route[di], late) < .05:
                continue
            for kind in range(2):
                if kind == 0:
                    ch, dis, soc, mode, powi, eni, cyi, reti = C,B,Q,BM,BP,BE,BC,BR
                    ec, ed = par[7], par[8]
                else:
                    ch, dis, soc, mode, powi, eni, cyi, reti = P,PD,PQ,PM,PP,PE,PC,PR
                    ec, ed = par[9], par[10]
                if q[ch,z,late] > 1.e-9 or (not allow_switch and q[mode,z,late] > .5):
                    continue
                power, energy, cycle, ret = st[z,powi], st[z,eni], st[z,cyi], st[z,reti]
                for early in range(late-1,-1,-1):
                    endroom = min(power-q[dis,z,late], sink_room(q,st,k,late,thermal), route_room(flow, route[di], late))
                    if endroom < .05:
                        break
                    if q[dis,z,early] > 1.e-9 or (not allow_switch and q[mode,z,early] < .5):
                        continue
                    ratio = ec*ed*ret**(late-early)
                    if ratio <= 0.:
                        continue
                    room = min(power-q[ch,z,early], endroom/ratio)
                    for t in range(early,late):
                        room = min(room, (energy-q[soc,z,t])/(dt*ec*ret**(t-early)))
                    if room < .05:
                        continue
                    for ni in range(neighbors.shape[1]):
                        ci = neighbors[z,ni]
                        if ci < 0:
                            break
                        j = int(route[ci,0])
                        for spill_id in (O, WW, SW):
                            x = min(room,q[spill_id,j,early],route_room(flow,route[ci],early))
                            unit = ratio*(st[k,TF] if thermal else voll) + (over if spill_id == O else spill) - cycle*(1+ratio)
                            if x < .05 or unit <= 0:
                                continue
                            q[spill_id,j,early] -= x
                            if spill_id == WW: q[WI,j,early] += x
                            if spill_id == SW: q[SO,j,early] += x
                            q[ch,z,early] += x
                            q[dis,z,late] += x*ratio
                            q[mode,z,early] = 1.
                            q[mode,z,late] = 0.
                            for t in range(early,late):
                                q[soc,z,t] += dt*ec*x*ret**(t-early)
                            if thermal:
                                q[T,k,late] -= x*ratio
                            else:
                                q[SL,k,late] = max(0.,q[SL,k,late]-x*ratio)
                            send(flow,route[ci],early,x)
                            send(flow,route[di],late,x*ratio)
                            saved += dt*x*unit
                            room -= x
                            moves += 1
                            if room < .05:
                                break
                        if room < .05:
                            break
    return q, flow, saved, moves

def metrics(c, q, seconds):
    f = q[2]
    dt = c.costs[0]
    plan = as_plan(q)
    served = c.dyn[:,:,0].sum()*dt-q[1]
    co2 = float(f[T].sum()*dt*THERMAL.emission_rate_t_per_mwh)
    return dict(eur=float(q[0]), eur_excl_ens=float(q[0]-c.costs[3]*q[1]), ens=float(q[1]), direct_co2_t=co2,
                direct_co2_t_per_mwh=co2/served if served>0 else None,
                gross_imports=float(plan["net_import"].sum()*dt),
                gross_exports=float(plan["net_export"].sum()*dt),
                cycle_mwh=float((f[C]+f[B]+f[P]+f[PD]).sum()*dt),
                seconds=float(seconds))

def build_cohort():
    old = json.loads((OLD/"cohort.json").read_bytes())["test"]
    meta = make(exclude={r["scenario_id"] for r in old}, namespace="native-storage-v1:")
    meta["dev"] = old
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"cohort.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("freeze","dev","test"),required=True)
    parser.add_argument("--cold", choices=("control","variant"))
    parser.add_argument("--index",type=int,default=0)
    a = parser.parse_args()
    if not (OUT/"cohort.json").exists(): build_cohort()
    if a.phase=="freeze": return
    torch.set_num_threads(1)
    t0=perf_counter()
    cc = torch.load(ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net = nn.Sequential(nn.Linear(cc["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cc["state"]);net.eval()
    recipes=torch.load(OLD/"coordinate.pt",weights_only=True)["fixed"]
    init=perf_counter()-t0
    cohort=json.loads((OUT/"cohort.json").read_bytes())[a.phase]
    if a.phase=="test":
        variants={"switch":True} if json.loads((OUT/"frozen_variant.json").read_text())["switch"] else {"fixed":False}
    else: variants={"fixed":False,"switch":True}
    if a.cold:
        assert a.phase=="test"
        cohort=[cohort[a.index]]
        if a.cold=="control": variants={}
    out=[]
    for row in cohort:
        t0=perf_counter()
        d,c,_,b=anchor(net,Path(row["path"]))
        assert d.scenario_id==row["scenario_id"]
        route=paths(c)
        base=min((apply(c,b,route,i)[0] for i in recipes),key=lambda q:q[0])
        base_time=perf_counter()-t0
        data=dict(row,control=metrics(c,base,base_time))
        if a.phase=="test" and not a.cold:
            data["control"]["audit"]=audit_physical(d,base)
        for name,sw in variants.items():
            t0=perf_counter()
            ids=[np.flatnonzero(route[:,1]==i) for i in range(len(c.st))]
            nbh=np.full((len(ids),max(map(len,ids))),-1,dtype=np.int64)
            for i,ii in enumerate(ids): nbh[i,:len(ii)]=ii
            q,f,s,k=shift(base[2],base[4],c.st,c.costs,route,nbh,sw)
            assert np.all(q[SL] <= base[2][SL]+1.e-7)
            result=(base[0]-s,q[SL].sum()*c.costs[0],q,base[3],f,base[5])
            added=perf_counter()-t0
            data[name]=dict(metrics(c,result,base_time+added),moves=int(k),added_seconds=added,
                            audit=None if a.cold else audit_physical(d,result))
        if a.cold:
            print(json.dumps(data),flush=True)
            return
        out.append(data)
        print(row["scenario_id"], round(base[1],1), [(v,round(data[v]["ens"],1)) for v in variants],flush=True)
    (OUT/(a.phase+".json")).write_text(json.dumps(dict(init_seconds=init, rows=out),indent=2),encoding="utf-8")

if __name__=="__main__": main()





