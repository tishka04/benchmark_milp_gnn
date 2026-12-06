"""Offline lower bound on cost at the hybrid's audited carbon and service."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

def run(job):
    from pyomo.environ import Constraint,SolverFactory,value
    from src.milp.defaults import THERMAL
    from src.milp.model import build_uc_model
    from src.milp.scenario_loader import load_scenario_data
    r,hybrid,limit,dst=job
    path=Path(r["file"])
    assert sha256(path.read_bytes()).hexdigest()==r["scenario_sha256"]
    data=load_scenario_data(path)
    model=build_uc_model(data)
    dt=data.dt_hours
    carbon=dt*THERMAL.emission_rate_t_per_mwh*sum(model.p_thermal[z,t] for z in model.Z for t in model.T)
    ue=dt*sum(model.unserved[z,t] for z in model.Z for t in model.T)
    model.offline_carbon_cap=Constraint(expr=carbon<=hybrid["direct_co2_t"]+1.e-4)
    model.offline_service_cap=Constraint(expr=ue<=hybrid["ens"]+1.e-4)
    s=SolverFactory("highs")
    for name,value0 in dict(time_limit=limit,threads=1,random_seed=102,mip_rel_gap=.0001).items():
        s.options[name]=value0
    result=s.solve(model,load_solutions=False)
    bound=result.problem.lower_bound
    bound=float(bound) if bound is not None and math.isfinite(bound) else None
    ref=r["reference_cost"]
    target=ref+.05*abs(ref)
    out=dict(uuid=r["uuid"],family=r["family"],status=str(result.solver.termination_condition),
             bound=bound,hybrid_eur=hybrid["eur"],target=target,unconstrained_reference=ref,
             unconstrained_certified=r["reference_certified"],carbon_cap=hybrid["direct_co2_t"],
             ens_cap=hybrid["ens"],limit=limit)
    if bound is not None:
        assert bound<=hybrid["eur"]+max(.01,1.e-8*abs(hybrid["eur"])),out
        out["certified_impossible_5pct"]=bound>target+.01
    if len(result.solution)>0:
        model.solutions.load_from(result)
        out.update(incumbent=float(value(model.obj)),co2=float(value(carbon)),ens=float(value(ue)))
        assert out["co2"]<=hybrid["direct_co2_t"]+.001
        assert out["ens"]<=hybrid["ens"]+.001
        out["witness_5pct"]=out["incumbent"]<=target+.01
    tmp=dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,indent=2));tmp.replace(dst)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","selection","scores","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--limit",type=float,default=20.)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    ids=json.loads((opt.selection/"protocol.json").read_bytes())["ids"]
    jobs=[]
    rows=[]
    for uid in ids:
        r=json.loads((opt.archive/(uid+".json")).read_bytes())
        if r["family"] not in ("high_criticality_scenarios","persona_mathematician_scenarios"):
            continue
        scores=json.loads((opt.scores/(uid+".json")).read_bytes())["refreshed8"]
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
            assert row["limit"]==opt.limit and row["carbon_cap"]==scores["direct_co2_t"]
            rows.append(row)
        else:
            jobs.append((r,scores,opt.limit,dst))
    assert len(rows)+len(jobs)==24
    with ProcessPoolExecutor(max_workers=opt.jobs) as pool:
        for fut in as_completed(pool.submit(run,j) for j in jobs):
            row=fut.result()
            rows.append(row)
            print(len(rows),row["family"],row["status"],row["bound"],row.get("incumbent"),flush=True)
    rep={}
    for f in ["all"]+sorted({r["family"] for r in rows}):
        rr=[r for r in rows if f=="all" or r["family"]==f]
        lo=[100.*(r["bound"]-r["unconstrained_reference"])/abs(r["unconstrained_reference"])
            for r in rr if r["bound"] is not None and abs(r["unconstrained_reference"])>1.]
        up=[100.*(min(r["hybrid_eur"],r.get("incumbent",float("inf")))-r["unconstrained_reference"])/abs(r["unconstrained_reference"])
            for r in rr if abs(r["unconstrained_reference"])>1.]
        rep[f]=dict(n=len(rr),bounds=len(lo),feasible_incumbents=sum("incumbent" in r for r in rr),
                    lower_gap_med=median(lo) if lo else None,upper_gap_med=median(up) if up else None,
                    impossible=sum(r.get("certified_impossible_5pct",False) for r in rr),
                    witness=sum(r.get("witness_5pct",False) or r["hybrid_eur"]<=r["target"]+.01 for r in rr),
                    unconstrained_ref_proven=sum(r["unconstrained_certified"] for r in rr))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()