"""Offline comparison of frozen native_service_v1 plans to cold HiGHS runs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def one(job):
    row, limit, dest, *opts = job
    from pyomo.environ import SolverFactory,value
    from src.milp.model import build_uc_model
    from src.milp.defaults import THERMAL
    from src.milp.scenario_loader import load_scenario_data
    path=Path(row["path"])
    d=load_scenario_data(path)
    assert d.scenario_id==row["scenario_id"]
    t=perf_counter()
    m=build_uc_model(d)
    s=SolverFactory("highs")
    s.options["time_limit"]=limit
    s.options["threads"]=1
    s.options["mip_rel_gap"]=0.0001
    s.options["random_seed"]=102
    r=s.solve(m,load_solutions=False)
    elapsed=perf_counter()-t
    lo=r.problem.lower_bound
    obj=dict(group=row["group"],path=str(path),scenario_id=d.scenario_id,limit=limit,
             termination=str(r.solver.termination_condition),build_and_solve_s=elapsed,
             lower_bound=float(lo) if lo is not None and math.isfinite(lo) else None)
    if len(r.solution)>0:
        m.solutions.load_from(r)
        obj.update(eur=float(value(m.obj)), ue=float(sum(value(m.unserved[z,t]) for z in m.Z for t in m.T)*d.dt_hours))
        obj.update(direct_co2_t=float(THERMAL.emission_rate_t_per_mwh*d.dt_hours*sum(value(m.p_thermal[z,t]) for z in m.Z for t in m.T)),
                   gross_imports=float(d.dt_hours*sum(value(m.net_import[t]) for t in m.T)),
                   gross_exports=float(d.dt_hours*sum(value(m.net_export[t]) for t in m.T)))
        obj["energy"]={name:float(d.dt_hours*sum(value(getattr(m,name)[z,t]) for z in m.Z for t in m.T))
                       for name in ("p_thermal","p_nuclear","p_wind","p_solar","h_release","h_spill","overgen_spill","dr_shed","b_charge","b_discharge","pumped_charge","pumped_discharge")}
        if opts and opts[0]:
            from .native_objective_components import objective_components
            obj["components"]=objective_components(m)
        obj["hydro_final_mwh"]=float(sum(value(m.h_level[z,m.T.last()]) for z in m.Z))
        if obj["lower_bound"] is not None:
            obj["reported_gap_pct"]=100.*(obj["eur"]-obj["lower_bound"])/max(1e-8,abs(obj["eur"]))
    out=Path(dest); tmp=out.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2),encoding="utf-8")
    tmp.replace(out)
    return obj

def summary(rows, refs):
    report={}
    for g in ("low","medium","high","all"):
        rr=[r for r in rows if g=="all" or r["group"]==g]
        pp=[(r,refs[r["scenario_id"]]) for r in rr if r["scenario_id"] in refs and "eur" in refs[r["scenario_id"]]]
        med=lambda x:median(x) if x else None
        report[g]=v=dict(n=len(rr),milp_incumbents=len(pp),
                         solver_optimal=sum(y["termination"]=="optimal" for _,y in pp),
                         milp_unserved_median=med([y["ue"] for _,y in pp]),
                         milp_mip_gap_median_pct=med([y["reported_gap_pct"] for _,y in pp if "reported_gap_pct" in y]),
                         milp_zero_unserved=sum(y["ue"]<=1e-6 for _,y in pp), arms={})
        for a in ("net_point","rule_point","base"):
            abs_gap=[x[a]["eur"]-y["eur"] for x,y in pp]
            rel=[100*(x[a]["eur"]-y["eur"])/abs(y["eur"]) for x,y in pp if abs(y["eur"])>1e-6]
            # True absolute regret belongs to [max(0, C-U), C-L], with U=min(C, incumbent).
            # Do not divide by an unknown optimum when its interval crosses zero.
            caps=[]; floors=[]
            for x,y in pp:
                lo=y["lower_bound"]; c=x[a]["eur"]; hi=min(c,y["eur"])
                if lo is None or min(abs(lo),abs(hi))<=1e-6 or lo*hi<=0: continue
                ends=[100*(c-z)/abs(z) for z in (lo,hi)]
                floors.append(min(ends)); caps.append(max(ends))
            limit_y=[x[a]["eur"]-y["lower_bound"] for x,y in pp if y["lower_bound"] is not None]
            v["arms"][a]=dict(median_extra_eur_vs_incumbent=med(abs_gap),
                median_gap_pct_vs_incumbent=med(rel), n_within_5pct_incumbent=sum(x<=5. for x in rel),
                n_incumbent_beaten=sum(z<-1.e-4 for z in abs_gap),
                n_within_5_certified=sum(x<=5 for x in caps),
                n_relative_bound=len(caps),
                bound_upper_median_eur=med(limit_y),
                n_median_relative_comparable=len(rel),
                median_unserved_mwh=med([x[a]["ue"] for x,_ in pp]),
                median_paired_extra_unserved=med([x[a]["ue"]-y["ue"] for x,y in pp]),
                zero_unserved=sum(x[a]["ue"]<=1.e-6 for x,_ in pp),
                no_worse_service=sum(x[a]["ue"]<=y["ue"]+1.e-6 for x,y in pp))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--limit",type=float,default=30.)
    p.add_argument("--jobs",type=int,default=6)
    p.add_argument("--summary-only",action="store_true")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    testcase=json.loads(a.eval.read_bytes())["test"]
    assert len(testcase)==len({r["scenario_id"] for r in testcase})==60
    ranked=sorted(testcase,key=lambda x:(x["group"]!="high",-x["zones"]))
    def file(r):
        return a.out/(r["group"]+"_"+r["scenario_id"]+".json")
    if not a.summary_only:
        jobs=[(r,a.limit,str(file(r))) for r in ranked if not file(r).exists()]
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            q={pool.submit(one,job):job for job in jobs}
            for f in as_completed(q):
                try:
                    v=f.result()
                    print(v["group"],v["path"],v["termination"],v.get("eur"),v["lower_bound"],flush=True)
                except Exception as e:
                    print("ERROR",q[f][0]["path"],repr(e),flush=True)
    refs={r["scenario_id"]:json.loads(file(r).read_bytes()) for r in testcase if file(r).exists()}
    for r in testcase:
        ref=refs.get(r["scenario_id"])
        if ref is None: continue
        assert ref["path"]==r["path"] and ref["limit"]==a.limit
        if ref["lower_bound"] is not None and r["net_point"]["eur"]<ref["lower_bound"]-max(1.e-4,abs(ref["lower_bound"])*1.e-8):
            raise ValueError(f"Network objective below valid lower bound: {r['path']}")
    out=dict(offline_only=True,evaluation_sha256=digest(a.eval),limit_seconds=a.limit,
            report=summary(testcase,refs),references=refs)
    if not a.summary_only: (a.out/"summary.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps(out["report"],indent=2),flush=True)

if __name__=="__main__":
    main()



