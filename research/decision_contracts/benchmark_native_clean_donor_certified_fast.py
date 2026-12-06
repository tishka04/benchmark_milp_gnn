"""Exact lower-bound fast path for local surplus trajectories, with teacher fallback."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_clean_donor_mix as m
from . import benchmark_native_clean_donor_student as student

@njit(cache=True)
def certificate(x,st,k,cap,avg,dt):
    H=x.shape[2];W=student.W
    idx=np.zeros(H,np.int64)
    start_lower_bound=0
    continuing=st[k,m.TU]>.5
    for h in range(H):
        t=x[m.T,k,h]
        if x[m.U,k,h]<.5:
            continuing=False
            continue
        if cap[h]+m.EPS>=t and t>m.EPS:
            idx[h]=W-1
        else:
            if not continuing:start_lower_bound+=1
            continuing=True
            if min(cap[h],t-st[k,m.TM])>m.EPS:idx[h]=W-2
        # A tie in the variable term could permit another equally valid teacher
        # trajectory. Use the teacher when the fast path is not unique enough.
        if idx[h] and avg[h]<=m.EPS:
            return False,np.zeros(H),np.zeros(H)
    good,d,u,v,_=student.validate_indices(x,st,k,cap,avg,idx,dt)
    if not good:return False,d,u
    if st[k,m.TK]>m.EPS and int(v.sum())>start_lower_bound:
        return False,d,u
    # Match the unique no-change state when the power has non-physical zeros.
    for h in range(H):
        if x[m.U,k,h]>.5 and x[m.T,k,h]<=m.EPS:return False,d,u
    return True,d,u


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","cohort","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    cases=json.loads(opt.cohort.read_bytes())["test"]
    conf=opt.out/"protocol.json"
    frozen=json.dumps(dict(ids=[it["scenario_id"] for it in cases],
                           code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if conf.exists():assert conf.read_text()==frozen
    else:conf.write_text(frozen)
    rows=[];teacher=m.choose
    for i,it in enumerate(cases):
        dst=opt.out/(it["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};times={arm:[] for arm in ("teacher","fast")}
            count={arm:[] for arm in times};stages={arm:[] for arm in times}
            for repeat in range(4):
                outputs={}
                order=("teacher","fast") if (i+repeat)%2==0 else ("fast","teacher")
                for arm in order:
                    nfast=0
                    def certified(*args):
                        nonlocal nfast
                        ok,d,u=certificate(*args)
                        if ok:
                            nfast+=1;return d,u
                        return teacher(*args)
                    t=perf_counter()
                    data,c,p,*_=m.build(net,recipes,rank,ck,dict(file=it["path"],uuid=it["scenario_id"]),[],m.CAP)
                    p=m.finish(c,p);p,_=m.apply_bounded(c,p,[0.,100.,500.,2000.])
                    paths=m.prepare(c,14)
                    p,_=m.run(c,p,"fill",paths,8)
                    start=perf_counter()
                    if arm=="fast":m.choose=certified
                    try:zz,info=m.mixed(c,p,"surplus",paths,8)
                    finally:m.choose=teacher
                    stages[arm].append(perf_counter()-start)
                    measures=m.a.verify(data,c,zz)
                    times[arm].append(perf_counter()-t)
                    count[arm].append(nfast)
                    row[arm]=dict(measures,**info)
                    outputs[arm]=zz
                base,alt=outputs["teacher"],outputs["fast"]
                same=all(np.allclose(base[k],alt[k],rtol=0.,atol=1.e-6) for k in (2,4,5))
                assert np.array_equal(base[2][m.SL],alt[2][m.SL])
                row["same_plan"]=same
                row["fast_certificates"]=count["fast"][-1]
            for arm,v in times.items():
                row[arm]["seconds"]=median(v[1:])
                row[arm]["stage_seconds"]=median(stages[arm][1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,row["same_plan"],row["fast_certificates"],row["teacher"]["checks"],flush=True)
    ans=dict(n=len(rows),same=sum(r["same_plan"] for r in rows),
             fast=sum(r["fast_certificates"] for r in rows),checks=sum(r["teacher"]["checks"] for r in rows))
    for k in ("eur","ens","direct_co2_t","seconds","stage_seconds"):
        v=np.asarray([r["fast"][k]-r["teacher"][k] for r in rows])
        ans[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                    lower=int((v< -1.e-8).sum()),higher=int((v>1.e-8).sum()))
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()