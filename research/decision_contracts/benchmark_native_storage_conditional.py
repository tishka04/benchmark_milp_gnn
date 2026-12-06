"""Offline conditional redispatch audit. Does not export labels or schedules."""
import argparse,json,logging,math
from pathlib import Path
from statistics import median
import torch
from pyomo.environ import Constraint, SolverFactory, Var, value
from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_storage_thermal_distill import source
from .benchmark_native_storage_thermal_shared_paths import shared
from .benchmark_native_decoder import as_plan
from .benchmark_low_transfer import evaluate
from .native_objective_components import objective_components

BINS=("u_thermal","v_thermal_startup","dr_active","b_charge_mode","pumped_charge_mode","import_mode")
FLEX=("dr_shed","dr_recover","dr_rebound","dr_shed_block",
      "b_charge","b_discharge","b_soc","pumped_charge","pumped_discharge","pumped_level",
      "h_level","h_release","h_spill")
MARKET=("net_import","net_export")

def freeze(m,names):
    for name in names:
        for v in getattr(m,name).values():
            if not v.fixed:
                val=float(value(v))
                v.fix(round(val) if v.is_binary() else val)

def check(m):
    gaps=[]
    for c in m.component_data_objects(Constraint,active=True):
        x=value(c.body)
        gaps.append(max(0.,value(c.lower)-x if c.has_lb() else 0.,x-value(c.upper) if c.has_ub() else 0.))
    for v in m.component_data_objects(Var,active=True):
        x=value(v)
        gaps.append(max(0.,v.lb-x if v.has_lb() else 0.,x-v.ub if v.has_ub() else 0.))
    return max(gaps,default=0.)

def rec(m,data):
    en={k:float(data.dt_hours*sum(value(v) for v in getattr(m,k).values())) for k in (
        "p_thermal","p_wind","p_solar","p_nuclear","h_release","net_export","net_import","unserved")}
    return dict(eur=float(value(m.obj)),parts=objective_components(m),energy=en)

def solve(data,mat,arm):
    m=d.build_uc_model(data)
    initial=evaluate(data,mat,model=m)
    assert not initial["infeasibilities"]
    freeze(m,BINS+("unserved",))
    if arm in ("dispatch","flex"):freeze(m,MARKET)
    if arm=="dispatch":freeze(m,FLEX+("p_nuclear",))
    last=data.periods[-1]
    for name in ("b_soc","pumped_level","h_level","dr_rebound"):
        for z in data.zones:
            v=getattr(m,name)[z,last]
            if not v.fixed:v.fix(value(v))
    assert not any(v.is_binary() and not v.fixed for v in m.component_data_objects(Var,active=True))
    assert check(m)<1.e-6
    solver=SolverFactory("highs")
    solver.options.update(dict(time_limit=35.,threads=1,random_seed=703))
    result=solver.solve(m,load_solutions=False)
    status=str(result.solver.termination_condition)
    if not len(result.solution):
        return dict(status=status,solution=False)
    m.solutions.load_from(result)
    info=rec(m,data)
    worst=check(m)
    assert worst<1.e-5
    info.update(status=status,solution=True,audit=worst)
    return info

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        p.add_argument("--"+a,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=[]
    arms=("dispatch","flex","market")
    for r in json.loads(opt.cohort.read_bytes())["test"][:6]:
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=source(net,recipes,rank,ck,r)
        _,(staged,_)=shared(c,q)
        mat=as_plan(staged)
        m=d.build_uc_model(data)
        assert not evaluate(data,mat,model=m)["infeasibilities"]
        base=rec(m,data)
        assert abs(base["eur"]-staged[0])<1.e-4
        row=dict(r,base=base)
        for arm in arms:
            row[arm]=solve(data,mat,arm)
            if row[arm].get("status")=="optimal":
                assert row[arm]["eur"]<=base["eur"]+1.e-3
                assert abs(row[arm]["energy"]["unserved"]-base["energy"]["unserved"])<1.e-6
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(row))
        tmp.replace(dst)
        print(r["scenario_id"],[(a,row[a]["status"],round(row[a].get("eur",base["eur"])-base["eur"])) for a in arms],flush=True)
        rows.append(row)
    report={"n":len(rows)}
    for arm in arms:
        subset=[r for r in rows if r[arm]["status"]=="optimal"]
        report[arm]={"optimal":len(subset)}
        if subset:
            report[arm].update(median_eur_delta=median(r[arm]["eur"]-r["base"]["eur"] for r in subset),
             median_thermal_mwh_delta=median(r[arm]["energy"]["p_thermal"]-r["base"]["energy"]["p_thermal"] for r in subset),
             median_vre_mwh_delta=median(sum(r[arm]["energy"][k]-r["base"]["energy"][k] for k in ("p_wind","p_solar")) for r in subset))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
