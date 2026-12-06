"""Bound further clean-for-fossil substitution with exact signed tree matching."""
import argparse
import json
from pathlib import Path
import numpy as np
from numba import njit
import torch

from . import benchmark_native_clean_donor_cover_rank as d
m=d.m

@njit(cache=True)
def match_upper(f,topo,supply,demand):
    # One commodity. Match inside each subtree before exposing its residual
    # supply or unmet demand across the parent edge, in the relevant direction.
    s=supply.copy();t=demand.copy()
    H=s.shape[1]; served=np.zeros(H); local=np.minimum(supply,demand).sum(0)
    for k,j,l,sg,cap in topo:
        k,j,l=int(k),int(j),int(l)
        for h in range(H):
            v=max(0.,min(s[k,h],t[k,h]))
            served[h]+=v
            if j<0:continue
            plus=max(0.,cap-sg*f[l,h])
            minus=max(0.,cap+sg*f[l,h])
            s[j,h]+=min(max(0.,s[k,h]-v),plus)
            t[j,h]+=min(max(0.,t[k,h]-v),minus)
    return served,local

def analyze(c,p,dt):
    x=p[2]
    renewable=np.maximum(0.,x[m.WW]+x[m.SW]+x[m.O])
    nuclear=np.maximum(0.,c.st[:,m.NC,None]-x[m.N])
    fossil=np.maximum(0.,x[m.T])
    above=np.maximum(0.,fossil-c.st[:,m.TM,None]*(x[m.U]>.5))
    def val(s,t):
        moved,local=match_upper(p[4],c.topology,s,t)
        return dict(mwh=float(dt*moved.sum()),local=float(dt*local.sum()),
                    hours=int(np.sum(moved>1.e-6)))
    return dict(renewable=val(renewable,fossil),clean=val(renewable+nuclear,fossil),
                renewable_above_min=val(renewable,above),clean_above_min=val(renewable+nuclear,above),
                inv_renewable=float(renewable.sum()*dt),inv_nuclear=float(nuclear.sum()*dt),
                inv_thermal=float(fossil.sum()*dt),unit_hours=int(np.sum(x[m.U]>.5)))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","previous","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    net,recipes=m.a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    m.clean_offers=d.offers_sparse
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
            q,_=d.rerank(c,p,"cover",paths,8)
            h=json.loads((opt.previous/(uid+".json")).read_bytes())
            assert h["family"]==it["family"]
            assert np.isclose(m.a.verify(data,c,q)["eur"],h["cover"]["eur"],rtol=1.e-10,atol=.001)
            row=dict(family=it["family"],base=analyze(c,p,data.dt_hours),cover=analyze(c,q,data.dt_hours))
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(len(rows),row["family"],round(row["cover"]["renewable"]["mwh"]),round(row["cover"]["clean"]["mwh"]),flush=True)
    ans={}
    for fam in sorted({r["family"] for r in rows}):
        rr=[r for r in rows if r["family"]==fam]
        ans[fam]=dict(n=len(rr))
        for arm in ("base","cover"):
            ans[fam][arm]={}
            for k,v in rr[0][arm].items():
                if isinstance(v,dict):
                    ans[fam][arm][k]={side:float(np.median([r[arm][k][side] for r in rr])) for side in v}
                else:ans[fam][arm][k]=float(np.median([r[arm][k] for r in rr]))
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()