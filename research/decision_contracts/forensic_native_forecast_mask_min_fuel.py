"""Evaluation only: minimum direct emissions conditional on a service-preserving thermal mask."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
from pathlib import Path
from statistics import median

def measure(job):
    from tempfile import TemporaryDirectory
    import numpy as np
    from highspy import Highs,HighsStatus,HighsModelStatus
    from pyomo.environ import Constraint,UnitInterval
    from src.milp.defaults import THERMAL
    from src.milp.scenario_loader import load_scenario_data
    from src.milp.model import build_uc_model
    it,dst,limit=job
    path=Path(it["path"])
    assert sha256(path.read_bytes()).hexdigest()==it["sha"]
    data=load_scenario_data(path)
    m=build_uc_model(data)
    tot=data.dt_hours*THERMAL.emission_rate_t_per_mwh*sum(m.p_thermal[z,t] for z in m.Z for t in m.T)
    ceiling=it["direct_co2_t"]+1.e-5
    m.cap_co2_bench=Constraint(expr=tot<=ceiling)
    zi={z:i for i,z in enumerate(data.zones)}
    ti={t:i for i,t in enumerate(data.periods)}
    for z in m.Z:
        for t in m.T:
            v=m.unserved[z,t]
            if not v.fixed:v.setub(min(v.ub if v.ub is not None else float("inf"),
                                     max(0.,it["ens"][zi[z]][ti[t]])+1.e-7))
    byid={}; thermal_cols={id(v) for v in m.p_thermal.values() if not v.fixed}
    for group in (m.u_thermal,m.v_thermal_startup,m.b_charge_mode,m.pumped_charge_mode,m.dr_active,m.import_mode):
        for v in group.values():
            if v.fixed:continue
            if group is m.u_thermal or group is m.v_thermal_startup:
                z,t=v.index()
                byid[id(v)]=(group is m.v_thermal_startup,zi[z],ti[t])
            v.domain=UnitInterval
    h=Highs()
    h.setOptionValue("threads",1)
    h.setOptionValue("time_limit",limit)
    h.setOptionValue("output_flag",False)
    with TemporaryDirectory(prefix="native-forecast-ceiling-") as root:
        lp=Path(root)/"case.lp"
        _,sid=m.write(str(lp),io_options={"symbolic_solver_labels":True})
        sym=m.solutions.symbol_map[sid]
        assert h.readModel(str(lp))==HighsStatus.kOk
        schema=h.getLp()
        row=[i for i,n in enumerate(schema.row_names_) if "cap_co2_bench" in n]
        assert len(row)==1
        ci=[]; combustion=[]; nc=len(schema.col_names_); bounds={a:[] for a in it["masks"]}
        for k,name in enumerate(schema.col_names_):
            obj=id(sym.bySymbol.get(name))
            if obj in thermal_cols:combustion.append(k)
            key=byid.get(obj)
            if key is None:continue
            isstart,i,j=key
            ci.append(k)
            for a,x in it["masks"].items():
                bounds[a].append(x[int(isstart)][i][j])
    idx=np.array(ci,np.int32)
    result={}
    assert h.changeRowBounds(row[0],-h.getInfinity(),h.getInfinity())==HighsStatus.kOk
    coefs=np.zeros(nc)
    coefs[combustion]=data.dt_hours*THERMAL.emission_rate_t_per_mwh
    assert h.changeColsCost(nc,np.arange(nc,dtype=np.int32),coefs)==HighsStatus.kOk
    for arm in ("own","clean","storage"):
        f=np.array(bounds[arm],dtype=float)
        assert h.changeColsBounds(len(idx),idx,f,f)==HighsStatus.kOk
        h.run()
        status=h.getModelStatus()
        rr=dict(status=h.modelStatusToString(status))
        if status==HighsModelStatus.kOptimal:
            rr["min_co2_t"]=float(coefs @ np.asarray(h.getSolution().col_value))
            rr["excess_t"]=rr["min_co2_t"]-it["direct_co2_t"]
        if arm=="own":assert rr.get("excess_t",float("inf"))<=.01
        result[arm]=rr
    result.update(uuid=it["uuid"],eur=it["eur"],greedy=it["greedy"])
    temp=dst.with_suffix(".tmp");temp.write_text(json.dumps(result));temp.replace(dst)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","known","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=3)
    parser.add_argument("--limit",type=float,default=18.)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    import torch
    from .benchmark_native_feedback_commit import build,a,CAP
    from .benchmark_native_forecast_clean_commit import propose
    from .benchmark_native_decoder import U,V,SL
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    jobs=[];rows=[]
    for it in json.loads(opt.cohort.read_bytes())["test"]:
        uid=it["scenario_id"];dst=opt.out/(uid+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        r=dict(file=it["path"],uuid=uid)
        data,c,p,*_=build(net,recipes,rank,ck,r,[],CAP)
        bm=a.verify(data,c,p)
        _,_,q,y,_=a.d.base(net,it)
        def pack_z(z):
            return [z[2][U].astype(int).tolist(),z[2][V].astype(int).tolist()]
        masks=dict(own=pack_z(p))
        greedy=json.loads((opt.known/(uid+".json")).read_bytes())
        for arm in ("clean","storage"):
            z,*_=propose(c,q,y,arm)
            masks[arm]=pack_z(a.d.dispatch(c,z))
        entry=dict(path=it["path"],uuid=uid,sha=sha256(Path(it["path"]).read_bytes()).hexdigest(),
                   eur=bm["eur"],direct_co2_t=bm["direct_co2_t"],ens=p[2][SL].tolist(),masks=masks,
                   greedy={x:greedy[x]["ens"]-greedy["control"]["ens"] for x in ("clean","storage")})
        jobs.append((entry,dst,opt.limit))
    with ProcessPoolExecutor(max_workers=opt.jobs) as pool:
        for f in as_completed([pool.submit(measure,x) for x in jobs]):
            ans=f.result()
            rows.append(ans)
            print(len(rows),[(k,ans[k]["status"]) for k in ("clean","storage")],flush=True)
    summary={}
    for arm in ("clean","storage"):
        xs=[r[arm]["excess_t"] for r in rows if "excess_t" in r[arm]]
        summary[arm]=dict(n=len(rows),statuses={s:sum(r[arm]["status"]==s for r in rows) for s in sorted({r[arm]["status"] for r in rows})},
                          median_when_optimal=median(xs) if xs else None,above_own_hybrid_cap=sum(x>.01 for x in xs),
                          feasible_from_greedy_ens_regresses=sum("excess_t" in r[arm] and r["greedy"][arm.removesuffix("_no_co2")]>1.e-6 for r in rows))
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
