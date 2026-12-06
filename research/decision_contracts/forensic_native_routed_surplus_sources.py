"""Attribute verified fossil substitution to actual spill and curtailment channels."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from . import benchmark_native_clean_donor_mix as m


def attribute(c,p,q,dt):
    x=p[2];y=q[2]
    gen={
        "disposal":x[m.O]-y[m.O],
        "wind":x[m.WW]-y[m.WW],
        "solar":x[m.SW]-y[m.SW],
        "nuclear":y[m.N]-x[m.N],
    }
    avoided=x[m.T]-y[m.T]
    assert np.min(np.stack(list(gen.values())))>=-1.e-6
    assert np.min(avoided)>=-1.e-6
    assert np.allclose(sum(a.sum(0) for a in gen.values()),avoided.sum(0),atol=1.e-6)
    assert np.array_equal(x[m.SL],y[m.SL])
    ans={k:float(dt*v.sum()) for k,v in gen.items()}
    for k,v in gen.items():
        ans[k+"_local_overlap_bound"]=float(dt*np.minimum(v,avoided).sum())
        ans[k+"_energy_value"]=float(dt*np.sum(v * (
            - c.costs[6] if k=="disposal" else
            - c.costs[4] if k in ("wind","solar") else c.st[:,m.NK,None]
        )))
    ans["fossil_energy"]=float(dt*avoided.sum())
    ans["fossil_cost_avoided"]=float(dt*np.sum(avoided*c.st[:,m.TF,None]))
    ans["startup_cost_avoided"]=float(np.sum((x[m.V]-y[m.V])*c.st[:,m.TK,None]))
    ans["n_hourly_ons_removed"]=int(np.sum((x[m.U]>.5)&(y[m.U]<.5)))
    ans["real_balance_change"]=float(np.abs(p[4]-q[4]).sum()*dt)
    ans["improvement"]=ans["fossil_cost_avoided"]+ans["startup_cost_avoided"]-sum(ans[k+"_energy_value"] for k in gen)
    return ans


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","previous","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    rows=[]
    for it in json.loads(opt.cohort.read_bytes())["test"]:
        uid=it["scenario_id"];dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,p,*_=m.build(net,recipes,rank,ck,dict(file=it["path"],uuid=uid),[],m.CAP)
            p=m.finish(c,p);p,_=m.apply_bounded(c,p,[0.,100.,500.,2000.])
            paths=m.prepare(c,14)
            p,_=m.run(c,p,"fill",paths,8)
            row={}; prior=json.loads((opt.previous/(uid+".json")).read_bytes())
            assert np.isclose(m.a.verify(data,c,p)["eur"],prior["base"]["eur"],rtol=1.e-10,atol=.001)
            for k in ("surplus","mixed"):
                q,_=m.mixed(c,p,k,paths,8)
                got=m.a.verify(data,c,q)
                assert np.isclose(got["eur"],prior[k]["eur"],rtol=1.e-10,atol=.001)
                detail=attribute(c,p,q,data.dt_hours)
                assert np.isclose(detail["improvement"],prior["base"]["eur"]-got["eur"],rtol=1.e-6,atol=.005)
                row[k]=detail
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(len(rows),row["surplus"]["fossil_energy"],flush=True)
    summary={}
    for arm in ("surplus","mixed"):
        summary[arm]={k:dict(total=float(sum(r[arm][k] for r in rows)),med=float(median(r[arm][k] for r in rows)))
                      for k in rows[0][arm]}
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()