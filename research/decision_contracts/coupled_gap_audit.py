"""Offline attribution of scheduling costs; never called by training or inference."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .coupled_grid import active_limits, decode, operating_cost, slices, validate
from .coupled_pilot import run
from .coupled_reference import solve_reference


def components(g,q):
    return dict(
        thermal=sum(float(u.fuel*np.sum(q.p[i])+u.online*np.sum(q.on[i])+
                    u.startup*np.count_nonzero(np.diff(q.on[i],prepend=0)==1))
                    for i,u in enumerate(g.plants)),
        emergency=float(g.backup_price*q.backup.sum()),
        spill=float(g.spill_price*q.spill.sum()),
        reserve=float(g.reserve_price*q.reserve.sum()),
        reserve_shortfall=float(g.reserve_shortfall_price*q.reserve_shortfall.sum()),
        demand_response=float(g.dr_price*q.deferred.sum()),
    )


def audit(config,out,seconds):
    cfg=json.loads(config.read_text(encoding="utf-8-sig"))
    out.mkdir(parents=True,exist_ok=False)
    reference={}
    reports=[]
    def solve(g,x,**kwargs):
        r=solve_reference(g,x,seconds,**kwargs)
        if r.plan is None or r.gap is None or r.gap>1.01e-4:
            raise RuntimeError(f"No sufficiently tight bound on {x.id}: {r}")
        return r
    with (out/"days.jsonl").open("w",encoding="utf-8") as file:
        def observe(g,test,z,p,mode,nz,t,strong,i):
            rows=[]
            for x in test:
                bits,a=p.action(p.embedding(z[x.id]))
                q=decode(g,x,bits,a)
                ar=a.copy()
                ar[slices(g,t)[1]]=1.
                renew=decode(g,x,bits,ar)
                if not validate(g,x,q) or not validate(g,x,renew):
                    raise RuntimeError("Bad decoded policy")
                key=(strong,x.id)
                if key not in reference:
                    zero=np.zeros_like(q.flow)
                    reference[key]=(solve(g,x),solve(g,x,fixed_flow=zero,fixed_reserve_flow=zero))
                full,island=reference[key]
                fixed=solve(g,x,fixed_on=q.on,fixed_flow=q.flow,fixed_reserve_flow=q.reserve_flow)
                free=solve(g,x,fixed_on=q.on)
                c=operating_cost(g,q)
                if not (c+1e-4>=fixed.lower and fixed.upper+1e-4>=free.lower and
                        free.upper+1e-4>=full.lower and island.upper+1e-4>=full.lower):
                    raise RuntimeError("Non-nested objective ordering")
                by_component={k:float(v-w) for (k,v),w in
                              zip(components(g,q).items(),components(g,full.plan).values())}
                if abs(sum(by_component.values())-(c-full.upper))>1e-5:
                    raise RuntimeError("Component discrepancy")
                row=dict(profile=x.id,strong=strong,start=i,
                         policy=c,renewables_first=operating_cost(g,renew),
                         fixed_on_and_wires=fixed.upper,fixed_on=free.upper,
                         island_optimum=island.upper,full=full.upper,
                         lower_fixed_on_and_wires=fixed.lower,lower_fixed_on=free.lower,
                         lower_island=island.lower,lower_full=full.lower,
                         max_mip_gap=max(r.gap for r in (fixed,free,island,full)),
                         on_share=float(q.on.mean()),optimal_on_share=float(full.plan.on.mean()),
                         abs_flow=float(np.abs(q.flow).sum()),opt_abs_flow=float(np.abs(full.plan.flow).sum()),
                         policy_limits=active_limits(g,q),ref_limits=active_limits(g,full.plan),
                         gap_components=by_component)
                rows.append(row)
                file.write(json.dumps(row)+"\n")
            # Verify deterministic replay against the archived run.
            old=next(r for r in cfg["runs"] if r["strong"]==strong and r["start"]==i)["arms"][mode]["cost"]
            if abs(mean(r["policy"] for r in rows)-old)>1e-6:
                raise RuntimeError(f"Replay mismatch: {old}")
            ks=("policy","renewables_first","fixed_on_and_wires","fixed_on","island_optimum","full",
                "on_share","optimal_on_share","abs_flow","opt_abs_flow")
            summary=dict(strong=strong,start=i,days=len(rows),**{k:mean(r[k] for r in rows) for k in ks},
                         max_mip_gap=max(r["max_mip_gap"] for r in rows),
                         gap_components={k:mean(r["gap_components"][k] for r in rows)
                                         for k in rows[0]["gap_components"]})
            reports.append(summary)
            file.flush()
            print(json.dumps(summary),flush=True)
        run(out/"replay",train_n=cfg["train_n"],test_n=cfg["test_n"],starts=cfg["starts"],
            epochs=cfg["epochs"],seed=cfg["seed"],matched=cfg["matched"],big_only=True,
            observe=observe,only_modes={"mixed"})
    (out/"summary.json").write_text(json.dumps(reports,indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seconds",type=float,default=10.)
    a=p.parse_args()
    audit(a.pilot,a.out,a.seconds)
