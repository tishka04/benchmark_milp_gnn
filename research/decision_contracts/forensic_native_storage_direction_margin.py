"""Evaluation only: restricted HiGHS comparisons, no exported solver dispatch."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

BINS={"u_thermal","v_thermal_startup","b_charge_mode","pumped_charge_mode","dr_active","import_mode"}
HYDRO={"h_release","h_spill","h_level"}
STORAGE={"b_charge","b_discharge","b_soc","pumped_charge","pumped_discharge","pumped_level"}
DR={"dr_shed","dr_recover","dr_rebound","dr_shed_block"}
ARMS=dict(all_continuous=set(), fixed_charge={"b_charge","pumped_charge"},
          fixed_discharge={"b_discharge","pumped_discharge"},
          fixed_storage=STORAGE, fixed_interzone={"flow"},
          fixed_storage_and_interzone=STORAGE|{"flow"})

def measure(job):
    from pyomo.environ import Constraint,UnitInterval,Var,value
    from highspy import Highs,HighsStatus,HighsModelStatus
    from .benchmark_low_transfer import evaluate
    from src.milp.defaults import THERMAL
    from src.milp.scenario_loader import load_scenario_data
    from src.milp.model import build_uc_model
    from src.operational_exit.physics import extract_dispatch,validate_dispatch
    from tempfile import TemporaryDirectory
    import numpy as np
    import logging
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    start=perf_counter()
    r,s,seed,dst,limit=job
    path=Path(r["file"])
    assert sha256(path.read_bytes()).hexdigest()==r["scenario_sha256"]
    data=load_scenario_data(path)
    packed={k:np.asarray(v) for k,v in json.loads(seed.read_bytes()).items()}
    m=build_uc_model(data)
    dt=data.dt_hours
    total=dt*THERMAL.emission_rate_t_per_mwh*sum(m.p_thermal[z,t] for z in m.Z for t in m.T)
    m.cap_co2=Constraint(expr=total<=s["direct_co2_t"]+1.e-5)
    for i,z in enumerate(data.zones):
        for j,t in enumerate(data.periods):
            v=m.unserved[z,t]
            if not v.fixed:v.setub(min(v.ub if v.ub is not None else float("inf"),max(0.,packed["unserved"][i,j])+1.e-7))
    proof=evaluate(data,packed,model=m)
    assert not proof["infeasibilities"] and abs(proof["objective"]-s["eur"])<.001
    fixed={}

    groups={}
    for group in m.component_objects(Var,active=True):
        name=group.local_name
        for v in group.values():
            if v.fixed:continue
            if name in BINS:
                fixed[id(v)]=round(value(v))
                v.domain=UnitInterval
            groups[id(v)]=(name,float(value(v)))
    ans=dict(family=r["family"],uuid=r["uuid"],reference=r["reference_cost"],base=s)
    h=Highs()
    h.setOptionValue("time_limit",limit)
    h.setOptionValue("threads",1)
    h.setOptionValue("output_flag",False)
    h.setOptionValue("primal_feasibility_tolerance",1.e-7)
    h.setOptionValue("dual_feasibility_tolerance",1.e-7)
    with TemporaryDirectory(prefix="native-ceilings-") as tmp:
        lp=Path(tmp)/"fixed.lp"
        _,sid=m.write(str(lp),io_options={"symbolic_solver_labels":True})
        sym=m.solutions.symbol_map[sid]
        assert h.readModel(str(lp))==HighsStatus.kOk
        phys=[sym.bySymbol.get(k) for k in h.getLp().col_names_]
    bounds=h.getLp()
    lowers=np.array(bounds.col_lower_)
    uppers=np.array(bounds.col_upper_)
    ix=np.asarray([i for i,v in enumerate(phys) if id(v) in fixed],dtype=np.int32)
    vals=np.asarray([fixed[id(phys[i])] for i in ix])
    assert len(ix)>0
    assert h.changeColsBounds(len(ix),ix,vals,vals)==HighsStatus.kOk
    for name,pin in ARMS.items():
        inds=np.array([i for i,v in enumerate(phys) if id(v) in groups and groups[id(v)][0] in pin],dtype=np.int32)
        values=np.array([groups[id(phys[i])][1] for i in inds])
        if name!="all_continuous":assert len(inds)>0
        if len(inds):assert h.changeColsBounds(len(inds),inds,values,values)==HighsStatus.kOk
        h.setOptionValue("time_limit",float(h.getRunTime())+limit)
        t0=perf_counter()
        h.run()
        stat=h.getModelStatus()
        res=dict(status=h.modelStatusToString(stat),seconds=perf_counter()-t0)
        if stat==HighsModelStatus.kOptimal:
            val=float(h.getObjectiveValue())
            assert val<=s["eur"]+.025
            assert name=="all_continuous" or val>=ans["all_continuous"].get("eur",-float("inf"))-.025
            for v0,pp in zip(h.getSolution().col_value,phys,strict=True):
                if pp is not None and not pp.fixed:pp.set_value(v0,skip_validation=True)
            dispatch=extract_dispatch(m)
            audit=validate_dispatch(data,dispatch)
            assert audit["valid"],audit
            assert abs(audit["cost"]-val)<.001
            z=dispatch["values"]
            assert np.max(np.array(z["unserved"])-packed["unserved"])<1.e-6
            assert value(total)<=s["direct_co2_t"]+.001
            for group in pin:
                np.testing.assert_allclose(z[group],packed[group],atol=1.e-6,rtol=0.)
            # Only aggregate scores are written; never export solver trajectories.
            res.update(eur=val,saving=s["eur"]-val,direct_co2_t=float(value(total)),ens=float(dt*np.sum(z["unserved"])))
        ans[name]=res
        if len(inds):assert h.changeColsBounds(len(inds),inds,lowers[inds],uppers[inds])==HighsStatus.kOk
    ans["elapsed_s"]=perf_counter()-start
    tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(ans));tmp.replace(dst)
    return ans

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("archive","selection","checkpoint","out","exclude"):
        parser.add_argument("--"+key,required=True,type=Path)
    parser.add_argument("--jobs",type=int,default=2)
    parser.add_argument("--limit",type=float,default=15.)
    parser.add_argument("--per-family",type=int,default=6)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    from . import benchmark_native_coverage_echo as e
    from .benchmark_native_decoder import as_plan,SL
    from .benchmark_native_water_dr_end_to_end import reroute
    from .benchmark_native_nuclear_thermal_tree import apply_tree
    import torch
    import numpy as np
    m=e.m
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    excluded=set(json.loads(opt.exclude.read_bytes())["ids"])
    groups={}
    for p in opt.selection.glob("*.json"):
        if len(p.stem)!=36 or p.stem in excluded:continue
        r=json.loads(p.read_bytes())
        groups.setdefault(r["family"],[]).append(p.stem)
    ids=[u for family in sorted(groups) for u in sorted(groups[family],key=lambda t:sha256(("dispatch-direction-v1|"+t).encode()).hexdigest())[:opt.per_family]]
    assert len(ids)==2*opt.per_family
    protocol=dict(ids=ids,code=sha256(Path(__file__).read_bytes()).hexdigest(),limit=opt.limit)
    conf=opt.out/"protocol.json"
    if conf.exists():assert json.loads(conf.read_bytes())==protocol
    else:conf.write_text(json.dumps(protocol,indent=2))
    starts=opt.out/"hybrid_starts";starts.mkdir(exist_ok=True)
    jobs=[];rows=[]
    for uid in ids:
        dst=opt.out/(uid+".json")
        if dst.exists():rows.append(json.loads(dst.read_bytes()));continue
        r=json.loads((opt.archive/(uid+".json")).read_bytes());assert r["uuid"]==uid
        data,c,_,q,_,_=e.replay(net,recipes,rank,ck,dict(file=r["file"],uuid=uid),[])
        route=m.prepare(c,14)
        qh,*_=reroute(c,q,("thermal",),route)
        qc,*_=reroute(c,q,("cancel_screened","thermal"),route)
        bm=m.a.verify(data,c,qh); cm=m.a.verify(data,c,qc)
        if cm["eur"]<bm["eur"]-1.e-6 and cm["direct_co2_t"]<=bm["direct_co2_t"]+1.e-6 and np.array_equal(qc[2][SL],qh[2][SL]):
            qh=qc
        p,*_=apply_tree(c,qh,False)
        s=m.a.verify(data,c,p)
        seed=starts/(uid+".json")
        seed.write_text(json.dumps({k:x.tolist() for k,x in as_plan(p).items()}))
        jobs.append((r,s,seed,dst,opt.limit))
        print("anchor",len(jobs),uid,flush=True)
    with ProcessPoolExecutor(max_workers=opt.jobs) as pool:
        for fut in as_completed([pool.submit(measure,j) for j in jobs]):
            a=fut.result();rows.append(a)
            print("audit",len(rows),a["family"],[(k,round(a[k]["saving"]) if "saving" in a[k] else a[k]["status"]) for k in ARMS],flush=True)
    summary={}
    for family in ["all"]+sorted(groups):
        rr=[r for r in rows if family=="all" or r["family"]==family]
        summary[family]=rep=dict(n=len(rr),pre_gap_median=median(100*(r["base"]["eur"]-r["reference"])/abs(r["reference"]) for r in rr))
        for a in ARMS:
            found=[r for r in rr if "eur" in r[a]]
            nested=[r[a]["eur"]-r["all_continuous"]["eur"] for r in found if "eur" in r["all_continuous"]]
            gaps=[100*(r[a]["eur"]-r["reference"])/abs(r["reference"]) for r in found]
            rep[a]=dict(optimal=len(found),saving_median=median(r[a]["saving"] for r in found) if found else None,
                        conditional_loss_median=median(nested) if nested else None,
                        final_gap_median=median(gaps) if gaps else None, within5=sum(g<=5 for g in gaps))
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
