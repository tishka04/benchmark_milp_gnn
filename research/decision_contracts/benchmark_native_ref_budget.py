"""Independent offline HiGHS replay of a frozen cohort at a specified budget."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from statistics import median
from .benchmark_native_service_milp import one,digest
from .summarize_native_frozen_refs import summarize

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,required=True)
    p.add_argument("--eval",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seconds",type=float,required=True)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("arms",nargs="+")
    a=p.parse_args()
    cases=json.loads(a.cohort.read_bytes())["test"]
    assert len(cases)==len({r["scenario_id"] for r in cases})
    ev=json.loads(a.eval.read_bytes())["rows"]
    assert {r["scenario_id"]:r["path"] for r in cases}=={r["scenario_id"]:r["path"] for r in ev}
    a.out.mkdir(parents=True,exist_ok=True)
    dest=a.out/"refs"
    dest.mkdir(exist_ok=True)
    todo=[]
    for r in cases:
        b=dest/(r["scenario_id"]+".json")
        if b.exists():
            v=json.loads(b.read_bytes())
            assert v["path"]==r["path"] and v["limit"]==a.seconds and v["scenario_id"]==r["scenario_id"]
        else:
            todo.append((r,a.seconds,str(b),True))
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for fut in as_completed([pool.submit(one,job) for job in todo]):
            v=fut.result()
            print(v["scenario_id"],v["termination"],v.get("eur"),flush=True)
    report=summarize(a.eval,dest,a.arms)
    report.update(offline=True,seconds=a.seconds,cohort_sha256=digest(a.cohort),evaluation_sha256=digest(a.eval))
    for arm in a.arms:
        ex=[]; rel=[]
        for r in ev:
            h=json.loads((dest/(r["scenario_id"]+".json")).read_bytes())
            if "eur" not in h:continue
            ex.append(r[arm]["eur_excl_ens"]-h["eur"]+h["components"]["ens"])
            if abs(h["eur"])>1.e-6:
                rel.append((r[arm]["eur"]-h["eur"])/abs(h["eur"]))
        report["arms"][arm].update(median_eur_excl_ens_vs_incumbent=median(ex) if ex else None,
                                   within_five_incumbent=sum(x<=.05 for x in rel))
    (a.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
