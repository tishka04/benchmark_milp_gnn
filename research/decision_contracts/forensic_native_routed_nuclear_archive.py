"""Evaluation only: replay physical clearing and diversified shutdown against frozen HiGHS."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .benchmark_native_whole_day_clean_commitment import a,build,CAP,SL,Q,PQ,DB
from . import benchmark_native_routed_nuclear_diversify as m

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    ids=json.loads((opt.archive/"protocol.json").read_bytes())["ids"]
    rows=[]
    for uid in ids:
        r=json.loads((opt.archive/(uid+".json")).read_bytes())
        if r["family"] not in ("high_criticality_scenarios","persona_mathematician_scenarios"):
            continue
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,p,bm,*_=build(net,recipes,rank,ck,dict(file=r["file"],uuid=uid),[],CAP)
            z=m.finish(c,p)
            base=a.verify(data,c,z)
            cleared,_=m.apply_bounded(c,z,[0.,100.,500.,2000.])
            paths=m.prepare(c,14)
            end,info=m.run(c,cleared,"fill",paths,8)
            assert all(np.array_equal(end[2][k],z[2][k]) for k in (SL,Q,PQ,DB))
            adj=a.verify(data,c,end)
            middle=a.verify(data,c,cleared)
            assert adj["eur"]<=base["eur"]+1.e-5 and adj["direct_co2_t"]<=base["direct_co2_t"]+1.e-5
            row=dict(family=r["family"],ref=r["reference_cost"],bound=r["reference_bound"],proven=r["reference_certified"],
                     base=base,clear=middle,di=adj,info=info)

            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        if len(rows)%10==0:print(len(rows),row["family"],flush=True)
    report={}
    for fam in sorted({r["family"] for r in rows}):
        rr=[r for r in rows if r["family"]==fam]
        c=report[fam]=dict(n=len(rr),proven=sum(r["proven"] for r in rr))
        for arm in ("base","clear","di"):
            de=np.array([100*(r[arm]["eur"]-r["ref"])/abs(r["ref"]) for r in rr if abs(r["ref"])>1.])
            ds=np.array([100*(r[arm]["eur"]-r["bound"])/abs(r["bound"]) for r in rr
                         if r["bound"] is not None and np.isfinite(r["bound"]) and abs(r["bound"])>1.])
            c[arm]=dict(gap_med=float(np.median(de)),gap_p90=float(np.quantile(de,.9)),within5=int(sum(de<=5.)),
                        bounds=len(ds),bounded_within5=int(sum(ds<=5.)), certified_ref_within5=sum(r["proven"] and abs(r["ref"])>1. and 100*(r[arm]["eur"]-r["ref"])/abs(r["ref"])<=5. for r in rr))
        for k in ("eur","ens","direct_co2_t"):
            vals=np.array([r["di"][k]-r["base"][k] for r in rr])
            c[k]=dict(med=float(np.median(vals)),total=float(sum(vals)),wins=int(sum(vals< -1.e-6)),losses=int(sum(vals>1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
