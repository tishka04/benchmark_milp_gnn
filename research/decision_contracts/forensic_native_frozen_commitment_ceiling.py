"""Offline restricted dispatch value with frozen hybrid decisions and emissions/service caps."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def measure(job):
    from pyomo.environ import Constraint,UnitInterval,Var,value
    from pyomo.contrib.appsi.solvers import Highs
    from .benchmark_low_transfer import evaluate
    from src.milp.defaults import THERMAL
    from src.milp.scenario_loader import load_scenario_data
    from src.milp.model import build_uc_model
    from src.operational_exit.physics import extract_dispatch,validate_dispatch
    import numpy as np
    import logging
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    r,hybrid,seed,dst,limit=job
    path=Path(r["file"])
    assert sha256(path.read_bytes()).hexdigest()==r["scenario_sha256"]
    data=load_scenario_data(path)
    packed={k:np.asarray(v) for k,v in json.loads(seed.read_bytes()).items()}
    m=build_uc_model(data)
    dt=data.dt_hours
    total=dt*THERMAL.emission_rate_t_per_mwh*sum(m.p_thermal[z,t] for z in m.Z for t in m.T)
    m.cap_co2=Constraint(expr=total<=hybrid["direct_co2_t"]+1.e-5)
    for i,z in enumerate(data.zones):
        for j,t in enumerate(data.periods):
            v=m.unserved[z,t]
            if not v.fixed:v.setub(min(v.ub if v.ub is not None else float("inf"),max(0.,packed["unserved"][i,j])+1.e-7))
    proof=evaluate(data,packed,model=m)
    assert not proof["infeasibilities"] and abs(proof["objective"]-hybrid["eur"])<.001
    binary=[]
    for group in m.component_objects(Var,active=True):
        if group.local_name not in ("u_thermal","v_thermal_startup","b_charge_mode","pumped_charge_mode","dr_active","import_mode"):continue
        for v in group.values():
            if v.fixed:continue
            binary.append((group.local_name,v))
            v.fix(round(value(v)))
    ref=r["reference_cost"]
    orig=hybrid["eur"]
    ans=dict(family=r["family"],uuid=r["uuid"],reference=ref,best=orig,reference_certified=r["reference_certified"])
    h=Highs()
    h.config.time_limit=limit
    h.config.load_solution=False
    h.highs_options.update(dict(threads=1,random_seed=102,primal_feasibility_tolerance=1.e-7,dual_feasibility_tolerance=1.e-7))
    for arm in ("fixed_all","fixed_thermal_relaxed_other"):
        if arm!="fixed_all":
            for name,v in binary:
                if name not in ("u_thermal","v_thermal_startup"):
                    v.unfix()
                    v.domain=UnitInterval
        res=h.solve(m)
        record=dict(status=str(res.termination_condition))
        if record["status"].endswith(".optimal"):
            res.solution_loader.load_vars()
            f=float(value(m.obj))
            assert f<=orig+.02
            assert value(total)<=hybrid["direct_co2_t"]+.001
            record.update(cost=f,saving=orig-f,gap_pct=100*(f-ref)/abs(ref),
                          share_gap_closed=(orig-f)/(orig-ref) if orig-ref>1. else None)
            if arm=="fixed_all":
                dispatch=extract_dispatch(m)
                aud=validate_dispatch(data,dispatch)
                assert aud["valid"],aud
                assert abs(aud["cost"]-f)<.001
                assert np.max(np.array(dispatch["values"]["unserved"])-packed["unserved"])<1.e-6
        ans[arm]=record
    if all("cost" in ans[k] for k in ("fixed_all","fixed_thermal_relaxed_other")):
        assert ans["fixed_thermal_relaxed_other"]["cost"]<=ans["fixed_all"]["cost"]+.02
    tmp=dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(ans));tmp.replace(dst)
    return ans


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","selection","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--limit",type=float,default=15.)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    ids=sorted(f.stem for f in opt.selection.glob("*.json") if len(f.stem)==36)
    assert len(ids)==24
    from .benchmark_native_feedback_commit import build,a,CAP
    from .benchmark_native_decoder import as_plan
    import torch
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    sd=opt.out/"starts";sd.mkdir(exist_ok=True)
    jobs=[];rows=[]
    for uid in ids:
        r=json.loads((opt.archive/(uid+".json")).read_bytes())
        dst=opt.out/(uid+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q,*_=build(net,recipes,rank,ck,r,[],CAP)
        score=a.verify(data,c,q)
        seed=sd/(uid+".json")
        seed.write_text(json.dumps({k:x.tolist() for k,x in as_plan(q).items()}))
        jobs.append((r,score,seed,dst,opt.limit))
    with ProcessPoolExecutor(max_workers=opt.jobs) as pool:
        for fut in as_completed([pool.submit(measure,j) for j in jobs]):
            x=fut.result()
            rows.append(x)
            print(len(rows),x["family"],[(k,x[k].get("gap_pct")) for k in ("fixed_all","fixed_thermal_relaxed_other")],flush=True)
    summary={}
    for f in ["all"]+sorted({r["family"] for r in rows}):
        rr=[r for r in rows if f=="all" or r["family"]==f]
        rep=summary[f]=dict(n=len(rr),ref_proven=sum(r["reference_certified"] for r in rr),
                            original_gap_median=median(100*(r["best"]-r["reference"])/abs(r["reference"]) for r in rr))
        for arm in ("fixed_all","fixed_thermal_relaxed_other"):
            xs=[r[arm] for r in rr if "cost" in r[arm]]
            rep[arm]=dict(optimal=len(xs),within5=sum(v["gap_pct"]<=5. for v in xs),
                          gap_med=median(v["gap_pct"] for v in xs) if xs else None,
                          saving_med=median(v["saving"] for v in xs) if xs else None,
                          fraction_closed=median(v["share_gap_closed"] for v in xs if v["share_gap_closed"] is not None) if any(v["share_gap_closed"] is not None for v in xs) else None)
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()