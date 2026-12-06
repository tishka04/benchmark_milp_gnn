"""Offline diagnosis only: reoptimize continuous variables at fixed ranker binaries.

Keep involuntary unserved MW no higher at any zone-hour than the frozen plan.
No result from this file is used by fitting or deployment.
"""
import argparse,json,os
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from statistics import median
from time import perf_counter

def dispatch_archive(a):
    import numpy as np
    import torch
    from torch import nn
    from src.milp.scenario_loader import load_scenario_data
    from .benchmark_native_service import run_rank
    from .benchmark_native_decoder import as_plan,pack
    torch.set_num_threads(1)
    ck=torch.load(a.checkpoint,weights_only=True)
    model=nn.Sequential(nn.Linear(ck["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    model.load_state_dict(ck["state"]);model.eval()
    jobs=[]
    for r in json.loads(a.eval.read_bytes())["test"]:
        if r["group"] not in a.groups: continue
        d=load_scenario_data(Path(r["path"])); c=pack(d)
        dest=a.out/(r["scenario_id"]+".npz")
        if not dest.exists():
            q, _=run_rank(c,model,"net_point")
            np.testing.assert_allclose(q[:2],[r["net_point"]["eur"],r["net_point"]["ue"]],rtol=1.e-10,atol=1.e-6)
            np.savez_compressed(dest,**as_plan(q))
        refpath=a.refs/(r["group"]+"_"+r["scenario_id"]+".json")
        ref=json.loads(refpath.read_bytes())
        assert r["scenario_id"]==ref["scenario_id"]
        jobs.append((r,ref,str(dest),str(a.out/(r["scenario_id"]+".json"))))
    return jobs

def one(job):
    import numpy as np
    from pyomo.environ import SolverFactory,UnitInterval,Var,value
    from src.milp.model import build_uc_model
    from src.milp.scenario_loader import load_scenario_data
    from src.milp.solve import _compute_cost_components
    r,ref,archive,output=job
    d=load_scenario_data(Path(r["path"])); m=build_uc_model(d)
    zz=list(d.zones); tt=list(d.periods); zidx={z:i for i,z in enumerate(zz)}
    out={}; clocks=list(m.T)
    with np.load(archive) as plan:
        for var in m.component_objects(Var,active=True):
            arr=plan[var.local_name]
            name=var.local_name
            if name=="flow": keys=[(l,t) for l in d.lines for t in tt]
            elif name in ("net_import","net_export","import_mode"): keys=tt
            elif name=="dr_shed_block": keys=[(z,t,k) for z in zz for t in tt for k in range(d.dr_num_blocks)]
            else: keys=[(z,t) for z in zz for t in tt]
            for key,x in zip(keys,arr.ravel(),strict=True):
                v=var[key]
                if v.fixed:
                    assert abs(value(v)-x)<=1.e-6,(v,x)
                v.set_value(float(x))
        original=_compute_cost_components(m)
        original["objective"]=float(value(m.obj))
        original["ue"]=sum(value(m.unserved[z,t]) for z in m.Z for t in m.T)*d.dt_hours
        np.testing.assert_allclose(original["objective"],r["net_point"]["eur"],rtol=1.e-9,atol=1e-4)
        rel=[]
        for var in m.component_objects(Var,active=True):
            for v in var.values():
                if v.is_binary() and not v.fixed:
                    if var.local_name not in ("u_thermal","v_thermal_startup"):
                        rel.append(v)
                    v.fix(round(value(v)))
                    v.domain=UnitInterval
        for z in zz:
            for t in tt:
                m.unserved[z,t].setub(float(plan["unserved"][zidx[z],t])+1.e-7)
    def solve(label):
        s=SolverFactory("highs")
        s.options["threads"]=1
        s.options["time_limit"]=45
        t0=perf_counter()
        res=s.solve(m,load_solutions=False)
        status=str(res.solver.termination_condition)
        if status!="optimal" or not len(res.solution):
            raise RuntimeError(f"{label} {status} {r['path']}")
        m.solutions.load_from(res)
        out[label]=_compute_cost_components(m)
        out[label]["objective"]=float(value(m.obj))
        out[label]["ue"]=sum(value(m.unserved[z,t]) for z in m.Z for t in m.T)*d.dt_hours
        out[label]["seconds"]=perf_counter()-t0
    solve("all_binaries_fixed")
    for v in rel: v.unfix()
    solve("thermal_binaries_fixed_relax_other")
    result=dict(group=r["group"],scenario_id=r["scenario_id"],path=r["path"],net=original,ref=ref,**out)
    tmp=Path(output).with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2),encoding="utf-8")
    tmp.replace(output)
    return result

def stat(rows):
    if not rows:return {}
    exp=lambda r,key:r["net"].get(key,0.)-r["all_binaries_fixed"].get(key,0.)
    loss=[max(0.,r["net"]["objective"]-r["ref"]["eur"]) for r in rows]
    ex=ranges=0
    fixed=[]
    for r,l in zip(rows,loss):
        f=r["all_binaries_fixed"]["objective"]
        if f<=r["ref"]["eur"]+1.e-4: ex+=1
        if l>1.e-4: fixed.append((r["net"]["objective"]-f)/l)
    return dict(n=len(rows),median_saving_all_binaries_fixed=median([exp(r,"objective") for r in rows]),
                median_saving_ratio_vs_incumbent_gap=median(fixed) if fixed else None,
                matches_or_beats_timed_milp=ex,
                median_before_gap=median(loss),
                median_after_lp_gap=median([r["all_binaries_fixed"]["objective"]-r["ref"]["eur"] for r in rows]),
                median_after_lp_relaxed_gap=median([r["thermal_binaries_fixed_relax_other"]["objective"]-r["ref"]["eur"] for r in rows]),
                median_continuous_remainder_upper_eur=median([r["all_binaries_fixed"]["objective"]-r["ref"]["lower_bound"] for r in rows]),
                paired_median_components={key:median([exp(r,key) for r in rows]) for key in
                 ("thermal_fuel","nuclear_fuel","thermal_startup","exports","imports","overgen_spill","solar_spill","wind_spill",
                  "demand_response","unserved_energy","battery_cycle","pumped_cycle","hydro_spill")})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval",type=Path,required=True);p.add_argument("--refs",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--groups",nargs="+",default=["high"]);p.add_argument("--jobs",type=int,default=5)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    jobs=dispatch_archive(a); print("Frozen arithmetic outputs ready:",len(jobs),flush=True)
    results=[]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for f in as_completed([pool.submit(one,j) for j in jobs]):
            try:
                r=f.result(); results.append(r)
                print(r["path"],r["net"]["objective"]-r["all_binaries_fixed"]["objective"],flush=True)
            except Exception as e: print("ERROR",repr(e),flush=True)
    results.sort(key=lambda r:r["path"])
    s={g:stat([r for r in results if r["group"]==g]) for g in a.groups}
    (a.out/"summary.json").write_text(json.dumps(s,indent=2),encoding="utf-8")
    print(json.dumps(s,indent=2),flush=True)
    if len(results)!=len(jobs): raise SystemExit(2)

if __name__=="__main__":
    main()

