"""Offline-only conditional optimization; never returns schedules for training."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter
from math import isclose, isfinite

import torch
from pyomo.environ import Constraint, SolverFactory, Var, value

from src.milp.defaults import THERMAL
from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_bridge_dr as shutdown
from .benchmark_native_dr_service import recover_service
from .benchmark_native_decoder import as_plan
from .benchmark_low_transfer import evaluate
from .native_objective_components import objective_components


def snapshots(m, data, co2):
    # The objective representation folds fixed variables into its constant.
    # Temporarily unfix for attribution only; restore before any solve.
    fixed=[v for v in m.component_data_objects(Var,active=True) if v.fixed]
    try:
        for v in fixed:
            v.unfix()
        parts=objective_components(m)
    finally:
        for v in fixed:
            v.fix()
    return dict(eur=float(value(m.obj)), co2_t=float(value(co2)),
                imports_mwh=data.dt_hours*sum(value(v) for v in m.net_import.values()),
                exports_mwh=data.dt_hours*sum(value(v) for v in m.net_export.values()),
                thermal_on_hours=data.dt_hours*sum(value(v) for v in m.u_thermal.values()),
                components=parts)


def solve(m, data, co2, limit, exact_ens, baseline):
    solver=SolverFactory("highs")
    solver.options.update(dict(time_limit=limit, threads=1, mip_rel_gap=0.0001, random_seed=102))
    start=perf_counter()
    result=solver.solve(m, load_solutions=False)
    status=str(result.solver.termination_condition)
    try:
        lb=float(result.problem.lower_bound)
    except (ValueError,TypeError):
        lb=float("nan")
    res=dict(status=status, seconds=perf_counter()-start,
             lower_bound=lb if isfinite(lb) else None)
    if not len(result.solution):
        return res
    m.solutions.load_from(result)
    x=snapshots(m,data,co2)
    assert max(abs(value(m.unserved[k])-v) for k,v in exact_ens)<1.e-6
    assert x["co2_t"]<=baseline["co2_t"]+1.e-4
    assert x["imports_mwh"]<=baseline["imports_mwh"]+1.e-4
    worst=0.
    for con in m.component_data_objects(Constraint,active=True):
        body=value(con.body)
        if con.has_lb():
            worst=max(worst,value(con.lower)-body)
        if con.has_ub():
            worst=max(worst,body-value(con.upper))
    assert worst<1.e-4
    assert all(abs(value(v)-round(value(v)))<1.e-5 for v in m.component_data_objects(Var,active=True) if v.is_integer())
    x.update(res,max_constraint_violation=worst,
             savings_eur=baseline["eur"]-x["eur"],
             components_delta={k:x["components"][k]-v for k,v in baseline["components"].items()})
    return x


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","eval","attribution","checkpoint","out"):
        p.add_argument("--"+a,type=Path,required=True)
    p.add_argument("--limit",type=float,default=20.)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rr=json.loads(opt.cohort.read_bytes())["test"]
    f=lambda r:json.loads((opt.attribution/(r["scenario_id"]+".json")).read_bytes())["net_ex_ens_gap"]
    assert len(rr)==24
    rr=sorted(rr,key=lambda r:(f(r),r["scenario_id"]))
    rows=[]
    for i in (0,7,15,23):
        r=rr[i]
        sid=r["scenario_id"]
        dst=opt.out/(sid+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=s.plan(net,recipes,rank,ck,r,"mixed")
        q,*_=s.apply(c,q,"cover",128)
        q,*_=shutdown.combined(c,q,64)
        q,*_=recover_service(c,q,8,True)
        m=d.build_uc_model(data)
        audit=evaluate(data,as_plan(q),model=m)
        prev=json.loads((opt.eval/(sid+".json")).read_bytes())["combo8"]
        assert not audit["infeasibilities"] and isclose(audit["objective"],prev["eur"],abs_tol=1.e-4,rel_tol=1.e-10)
        co2=data.dt_hours*THERMAL.emission_rate_t_per_mwh*sum(m.p_thermal.values())
        baseline=snapshots(m,data,co2)
        assert isclose(baseline["co2_t"],prev["direct_co2_t"],abs_tol=1.e-5,rel_tol=1.e-10)
        fixed_ens=[(k,float(value(v))) for k,v in m.unserved.items()]
        for k,v in fixed_ens:
            m.unserved[k].fix(v)
        m.diagnostic_co2=Constraint(expr=co2<=baseline["co2_t"]+1.e-6)
        m.diagnostic_import=Constraint(expr=data.dt_hours*sum(m.net_import.values())<=baseline["imports_mwh"]+1.e-6)
        bins=[v for v in m.component_data_objects(Var,active=True) if v.is_integer() and not v.fixed]
        thermal_vars={"u_thermal","v_thermal_startup"}
        assert any(v.parent_component().local_name in thermal_vars for v in bins)
        for v in bins:
            v.fix(round(value(v)))
        assert all(v.fixed for v in m.component_data_objects(Var,active=True) if v.is_integer())
        row=dict(r, rank_1based=i+1,baseline=baseline, reference_gap_ex_ens=f(r))
        for arm in ("fixed_modes_lp","release_thermal_mip","release_all_mip"):
            if arm!="fixed_modes_lp":
                for v in bins:
                    if v.fixed and (arm=="release_all_mip" or v.parent_component().local_name in thermal_vars):
                        v.unfix()
            row[arm]=solve(m,data,co2,opt.limit,fixed_ens,baseline)
            print(i+1,arm,row[arm]["status"],round(row[arm].get("savings_eur",0)),flush=True)
        dst.with_suffix(".tmp").write_text(json.dumps(row))
        dst.with_suffix(".tmp").replace(dst)
        rows.append(row)
    summary={}
    for arm in ("fixed_modes_lp","release_thermal_mip","release_all_mip"):
        solved=[r[arm] for r in rows if "savings_eur" in r[arm]]
        summary[arm]=dict(n=len(solved),certified=sum(r["status"]=="optimal" for r in solved),
                          median_savings=median(r["savings_eur"] for r in solved) if solved else None)
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__=="__main__":
    main()

