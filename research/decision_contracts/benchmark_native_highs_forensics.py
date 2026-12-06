"""Offline audit and paired counterfactuals; never consumed by training."""
import argparse,json,math
from pathlib import Path
from statistics import median
from concurrent.futures import ProcessPoolExecutor,as_completed

FIELDS="p_thermal u_thermal v_thermal_startup p_nuclear p_wind p_solar h_release h_level h_spill b_charge b_discharge b_soc pumped_charge pumped_discharge pumped_level dr_shed dr_recover overgen_spill spill_wind spill_solar unserved net_import net_export"
def trace(m):
    from pyomo.environ import value
    from pyomo.repn import generate_standard_repn
    from .native_objective_components import GROUP,objective_components
    ts=list(m.T); ix={t:i for i,t in enumerate(ts)}
    h={k:[0.]*len(ts) for k in FIELDS.split()}
    co={k:[0.]*len(ts) for k in set(GROUP.values())}
    for k,a in h.items():
        v=getattr(m,k)
        for key in v:
            a[ix[key[1] if isinstance(key,tuple) else key]]+=float(value(v[key]))
    rep=generate_standard_repn(m.obj.expr,compute_values=False)
    for c,v in zip(rep.linear_coefs,rep.linear_vars):
        k=v.index(); co[GROUP[v.parent_component().local_name]][ix[k[1] if isinstance(k,tuple) else k]]+=float(value(c)*value(v))
    parts=objective_components(m)
    assert all(math.isclose(math.fsum(a),parts[k],abs_tol=1e-4,rel_tol=1e-9) for k,a in co.items())
    return dict(eur=float(value(m.obj)),components=parts,hourly=h,hourly_eur=co,periods=ts)

def run(job):
    from pyomo.environ import SolverFactory
    from .benchmark_native_surplus_gnn import get_models
    from .benchmark_native_residual_long_surplus import torch,np,get_ctl,delay,prepare,sub,T,U,TF,TM,build_uc_model
    from .benchmark_native_decoder import as_plan
    from .benchmark_low_transfer import evaluate
    row,expected,old,tag,path=job
    import logging
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=get_models()
    d,c,b,rr,ix=get_ctl(net,recipes,row)
    q,f,g,_,_=delay(b[2],b[4],c.st,c.costs,rr,ix,False)
    rr,ix=prepare(c,14)
    score=(np.maximum(0.,q[T]-q[U]*c.st[:,TM,None])*c.st[:,TF,None]).ravel()
    order=np.argsort(-score,kind="stable")
    diff,*_=sub(q,f,c.st,c.costs,rr,ix,order[score[order]>1.e-8],1)
    plan=as_plan((b[0]-g+diff,b[1],q,b[3],f,b[5]))
    m=build_uc_model(d); audit=evaluate(d,plan,model=m)
    assert not audit["infeasibilities"] and math.isclose(audit["objective"],expected["eur"],abs_tol=1e-4,rel_tol=1e-10)
    r=dict(scenario_id=row["scenario_id"],tag=tag,zones=row["zones"],dt=d.dt_hours,ours=trace(m),archived=old)
    if tag:
        m=build_uc_model(d)
        def solve(seconds):
            s=SolverFactory("highs"); s.options.update(dict(time_limit=seconds,threads=1,mip_rel_gap=.0001,random_seed=102))
            sol=s.solve(m,load_solutions=False)
            lo=sol.problem.lower_bound
            result=dict(termination=str(sol.solver.termination_condition),lower_bound=float(lo) if lo is not None and math.isfinite(lo) else None)
            if len(sol.solution):
                m.solutions.load_from(sol); result.update(trace(m))
            return result
        r["reference"]=solve(30.)
        if tag=="median":
            changed=[]
            for i,z in enumerate(d.zones):
                for j,t in enumerate(d.periods):
                    m.unserved[z,t].fix(float(plan["unserved"][i,j]))
                    v=m.u_thermal[z,t]
                    if not v.fixed:
                        changed.append(v); v.fix(round(float(plan["u_thermal"][i,j])))
            r["fixed_thermal_and_ens"]=solve(60.)
            for v in changed: v.unfix()
            r["fixed_ens"]=solve(60.)
    path=Path(path); tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(r)); tmp.replace(path)
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("root",type=Path); p.add_argument("--jobs",type=int,default=3)
    a=p.parse_args(); root=a.root; dest=root/"forensics"; dest.mkdir(exist_ok=True)
    data=[]
    for r in json.loads((root/"cohort.json").read_bytes())["test"]:
        sid=r["scenario_id"]+".json"
        old=json.loads((root/"refs30"/sid).read_bytes())
        if "eur" not in old: continue
        assert old["path"]==r["path"] and old["scenario_id"]==r["scenario_id"]
        ours=json.loads((root/"eval"/sid).read_bytes())["hop14"]
        data.append((r,ours,old))
    delta=lambda a:a[1]["eur"]-a[2]["eur"]
    data.sort(key=delta)
    middle=data[len(data)//2]; high=data[-1]
    closest=min((x for x in data if x!=middle and x!=high and delta(x)>0),key=lambda x:abs(x[1]["ens"]-x[2]["ue"]))
    pick={x[0]["scenario_id"]:tag for x,tag in [(middle,"median"),(high,"largest"),(closest,"closest_ens")]}
    jobs=[(*x,pick.get(x[0]["scenario_id"]),str(dest/(x[0]["scenario_id"]+".json"))) for x in data]
    rows=[]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futures=[]
        for x in sorted(jobs,key=lambda x:x[3] is None):
            path=Path(x[4])
            if path.exists(): rows.append(json.loads(path.read_bytes()))
            else: futures.append(ex.submit(run,x))
        for f in as_completed(futures):
            r=f.result();rows.append(r);print(r["tag"],r["scenario_id"],flush=True)
    med=lambda k:median(r["ours"]["components"][k]-r["archived"]["components"][k] for r in rows)
    report=dict(n=len(rows),median_gap=median(r["ours"]["eur"]-r["archived"]["eur"] for r in rows),
                median_excl_ens=median((r["ours"]["eur"]-r["ours"]["components"]["ens"])-
                                       (r["archived"]["eur"]-r["archived"]["components"]["ens"]) for r in rows),
                components={k:med(k) for k in rows[0]["ours"]["components"]},selected=pick)
    (dest/"summary.json").write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=="__main__": main()

