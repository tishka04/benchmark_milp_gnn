"""Shift charging from fossil-backed hours to surplus clean energy, no discharge changes."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_market_root_preview import plan
from .benchmark_native_storage_cancel import room_path, reverse_room, send_path, thermal_room
from .benchmark_native_decoder import (
    C, B, Q, BM, P, PD, PQ, PM, BP, BE, BC, BR, PP, PE, PC, PR,
    T, TF, WW, WI, SW, SO, O,
)
from .benchmark_native_topology_cache import PathCache
from .benchmark_native_signal_portfolio import guard


@njit(cache=True)
def move_charge(q0, f0, st, par, routes, near):
    q, f = q0.copy(), f0.copy()
    dt, spill, over = par[0], par[4], par[6]
    n, horizon = q[T].shape
    eps = .05
    saved, moves, mw_removed, mw_added = 0., 0, 0., 0.
    for z in range(n):
        for kind in range(2):
            if kind == 0:
                ch, dis, soc, mode = C, B, Q, BM
                power, energy, cycle, ret = st[z,BP],st[z,BE],st[z,BC],st[z,BR]
                ec = par[7]
            else:
                ch, dis, soc, mode = P, PD, PQ, PM
                power, energy, cycle, ret = st[z,PP],st[z,PE],st[z,PC],st[z,PR]
                ec = par[9]
            if power < eps or min(ret, ec) <= 0.:
                continue
            # Only replace originally booked charging. Do not shift the same MWh twice.
            booked = q[ch,z].copy()
            for old in range(horizon):
                if booked[old] < eps:
                    continue
                for new in range(horizon):
                    if booked[old] < eps:
                        break
                    if old == new or q[dis,z,new] > 1.e-10:
                        continue
                    ratio = ret**(new-old)
                    if ratio <= 1.e-12:
                        continue
                    limit = min(booked[old], q[ch,z,old], (power-q[ch,z,new])/ratio)
                    if new < old:
                        for h in range(new,old):
                            limit = min(limit,(energy-q[soc,z,h])/(dt*ec*ratio*ret**(h-new)))
                    else:
                        for h in range(old,new):
                            limit = min(limit,q[soc,z,h]/(dt*ec*ret**(h-old)))
                    if limit < eps:
                        continue
                    for j in near[z]:
                        if j < 0 or limit < eps:
                            break
                        fossil_route = routes[j]
                        donor = int(fossil_route[0,0])
                        available = min(limit,thermal_room(q,st,donor,old),
                                        reverse_room(f,fossil_route,old))
                        if available < eps:
                            continue
                        for k in near[z]:
                            if k < 0 or available < eps:
                                break
                            clean_route = routes[k]
                            source = int(clean_route[0,0])
                            for w in (WW,SW,O):
                                reward = st[donor,TF]+cycle*(1-ratio)+ratio*(over if w==O else spill)
                                if reward <= 0.:
                                    continue
                                a = min(available,q[w,source,new]/ratio,
                                        room_path(f,clean_route,new)/ratio)
                                if a < eps:
                                    continue
                                v = a*ratio
                                q[T,donor,old] -= a
                                q[w,source,new] -= v
                                if w==WW:
                                    q[WI,source,new] += v
                                if w==SW:
                                    q[SO,source,new] += v
                                q[ch,z,old] -= a
                                q[ch,z,new] += v
                                q[mode,z,new] = 1.
                                if new < old:
                                    for h in range(new,old):
                                        q[soc,z,h] += dt*ec*v*ret**(h-new)
                                else:
                                    for h in range(old,new):
                                        q[soc,z,h] -= dt*ec*a*ret**(h-old)
                                send_path(f,fossil_route,old,-a)
                                send_path(f,clean_route,new,v)
                                booked[old] -= a
                                limit -= a
                                available -= a
                                saved += dt*reward*a
                                mw_removed += dt*a
                                mw_added += dt*v
                                moves += 1
                                if available < eps:
                                    break
    return q, f, saved, moves, mw_removed, mw_added


def edit(c,q):
    rr, ix = PathCache()(c,8)
    x,f,g,k,removed,added = move_charge(q[2],q[4],c.st,c.costs,rr,ix)
    assert np.array_equal(x[[B,PD]],q[2][[B,PD]])
    assert np.array_equal(x[[Q,PQ],:,-1],q[2][[Q,PQ],:,-1])
    out = (q[0]-g,q[1],x,q[3],f,q[5])
    assert guard(c,q,out,True)
    return out, dict(moves=k,thermal_mwh=removed,clean_mwh=added)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cohort","checkpoint","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    opt = parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,q=plan(net,recipes,rank,ck,r,"control")
            model=b.d.build_uc_model(data)
            edit(c,q)  # pay compilation and warm up outside measurements
            stats={}
            elapsed={k:[] for k in ("base","shift")}
            for j in range(3):
                for k in (("base","shift") if (i+j)%2==0 else ("shift","base")):
                    tic=perf_counter()
                    data,c,q=plan(net,recipes,rank,ck,r,"control")
                    if k=="shift":
                        x,work=edit(c,q)
                    else:
                        x=q
                    stats[k]=b.validate(data,c,x,model,0.)
                    elapsed[k].append(perf_counter()-tic)
            for k in elapsed:
                stats[k]["seconds"]=median(elapsed[k])
            row=dict(r,**stats,**work)
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1, row["moves"], round(row["shift"]["eur"]-row["base"]["eur"]),flush=True)
    summary=dict(n=len(rows),max_audit=max(r[k]["audit"] for r in rows for k in ("base","shift")))
    for k in ("eur","ens","direct_co2_t","seconds"):
        a=np.array([r["shift"][k]-r["base"][k] for r in rows])
        summary[k]=dict(med=float(np.median(a)),p90=float(np.quantile(a,.9)),
                        total=float(a.sum()),lower=int(sum(a< -1.e-6)),higher=int(sum(a>1.e-6)))
    summary["thermal_mwh_med"]=median(r["thermal_mwh"] for r in rows)
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
