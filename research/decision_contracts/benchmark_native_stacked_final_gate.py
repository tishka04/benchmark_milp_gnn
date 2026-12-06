"""Matched archive replay of the newer shutdown transactions through the entire audited hybrid."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_best_archive as a
from . import benchmark_native_shutdown_cover as cover
from .benchmark_native_shutdown_bridge_reach import run as bridge
from .benchmark_native_best_cycle_archive import cancel_clean,reverse_clean
from .benchmark_native_cache_reinvest import tail
from .benchmark_native_topology_cache import PathCache,install
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_decoder import Q,PQ
from .benchmark_native_shutdown_combined_cut import continuation
from .benchmark_native_shutdown_online_backup import run as with_backup
from .benchmark_native_shutdown_ramp_programmed import programmed
from . import benchmark_native_shutdown_ramp_spare as ramp


def prefixes(net,recipes,rank,ck,r,arm):
    memo=PathCache()
    case=dict(path=r["file"],scenario_id=r["uuid"])
    with install(memo):
        data,c,q=cover.plan(net,recipes,rank,ck,case,"mixed")
        q,*_=cover.apply(c,q,"cover",128)
        first,_=bridge(c,q,4,64)
        revised,_=bridge(c,first,8,64)
        early=tail(c,first)
        orig=tail(c,revised)
        control=orig if guard(c,early,orig,True) and orig[0]<early[0]-1.e-7 else early
        if arm=="control":
            return data,c,memo,control,control
        stacked,_=with_backup(c,revised,True,16)
        stacked,_=continuation(c,stacked,True,16)
        old=ramp.new_menu
        try:
            ramp.new_menu=programmed
            stacked,_=ramp.next_stage(c,stacked,True,16)
        finally:
            ramp.new_menu=old
        new=tail(c,stacked)
        candidate=new if guard(c,control,new,True) and new[0]<control[0]-1.e-7 else control
    return data,c,memo,control,candidate

def finish(c,q,memo):
    q=a.extend(c,q,14,memo)
    t,_,_=a.apply_tree(c,q,False)
    final,_,_=a.policy(c,q,memo(c,14),memo(c,4),"bridge",t)
    final=a.apply(c,final,"either")[0]
    paths=PathCache()(c,8)
    x,f,g,_,_=cancel_clean(final[2],final[4],c.st,c.costs,*paths,True)
    x,f,h,_=reverse_clean(x,f,c.st,c.costs,*paths,True)
    w=(final[0]-g-h,final[1],x,final[3],f,final[5])
    assert guard(c,final,w,True)
    assert np.allclose(x[[Q,PQ],:,-1],final[2][[Q,PQ],:,-1],atol=1.e-8,rtol=0.)
    return w



def hybrid(net,recipes,rank,ck,r,arm):
    data,c,memo,q,z=prefixes(net,recipes,rank,ck,r,arm)
    cont=finish(c,q,memo)
    cm=a.verify(data,c,cont)
    if z is q:
        return cm
    new=finish(c,z,memo)
    nm=a.verify(data,c,new)
    # Plans are both already valid. Prefer the stack only if it does
    # not sacrifice the control's cost, direct CO2 or zonal-hourly service.
    from .benchmark_native_decoder import SL
    if (nm["eur"]<=cm["eur"]+1.e-6 and
        nm["direct_co2_t"]<=cm["direct_co2_t"]+1.e-6 and
        np.all(new[2][SL]<=cont[2][SL]+1.e-8)):
        return nm
    return cm
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","selection","compare","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--repeats",type=int,default=2)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    ids=json.loads((opt.selection/"protocol.json").read_bytes())["ids"]
    assert len(set(ids))==len(ids)==72
    conf=dict(ids=ids,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              repeats=opt.repeats,description="whole audited hybrid, refreshed8 vs audited final fallback with same shared prefix where possible; actual budgets differ")
    spec=opt.out/"protocol.json"
    if spec.exists():
        assert json.loads(spec.read_bytes())==conf
    else:
        spec.write_text(json.dumps(conf))
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=[]
    for i,uid in enumerate(ids):
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            r=json.loads((opt.archive/(uid+".json")).read_bytes())
            assert hashlib.sha256(Path(r["file"]).read_bytes()).hexdigest()==r["scenario_sha256"]
            saved=json.loads((opt.compare/(uid+".json")).read_bytes())["refreshed8"]
            row={k:r[k] for k in ("uuid","family","reference_cost","reference_certified")}
            times={k:[] for k in ("control","stacked")}
            for j in range(opt.repeats):
                order=("control","stacked") if (j+i)%2==0 else ("stacked","control")
                for arm in order:
                    t=perf_counter()
                    row[arm]=hybrid(net,recipes,rank,ck,r,arm)
                    times[arm].append(perf_counter()-t)
            for k in ("eur","ens","direct_co2_t"):
                assert np.isclose(row["control"][k],saved[k],rtol=1.e-10,atol=.001),(uid,k,row["control"][k],saved[k])
            for arm in times:
                row[arm]["seconds"]=median(times[arm][1:] or times[arm])
                ref=row["reference_cost"]
                row[arm]["gap_pct"]=100.*(row[arm]["eur"]-ref)/abs(ref) if ref is not None and abs(ref)>1. else None
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1,row["family"],round(row["stacked"]["eur"]-row["control"]["eur"]),flush=True)
    report={}
    for f in ["all"]+list(dict.fromkeys(r["family"] for r in rows)):
        rr=[r for r in rows if f=="all" or r["family"]==f]
        s=report[f]=dict(n=len(rr),proven=sum(r["reference_certified"] for r in rr),gaps={})
        for arm in ("control","stacked"):
            z=[r[arm]["gap_pct"] for r in rr if r[arm]["gap_pct"] is not None]
            s["gaps"][arm]=median(z) if z else None
        for k in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r["stacked"][k]-r["control"][k] for r in rr])
            s[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),total=float(z.sum()),
                      lower=int((z< -1.e-6).sum()),higher=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
