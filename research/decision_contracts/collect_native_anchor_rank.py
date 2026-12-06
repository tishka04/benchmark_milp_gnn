"""Collect solver-free interval labels for an independent distillation split."""
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_anchor_carbon_swap import root_trial
from .benchmark_native_anchor_tree_credit import route_credit
from .benchmark_native_decoder import T,U,TR,TS,TD,TM,TP,TU,TC,TF,TK


@njit(cache=True)
def labels(x,m,st,par,root,budget):
    p=x[T,root];on=x[U,root];nt=len(on)
    a=st[root];r=a[TR]
    dt,tariff=par[0],-par[2]
    items=[]
    if min(budget,a[TC])<=1.e-8 or tariff<=a[TF]:
        return items
    for s in range(nt):
        if on[s]>.5:continue
        hi0=np.zeros(nt-s)
        for h in range(s,nt):
            hi0[h-s]=min(a[TC],par[12]-(m[1,h]-m[0,h]))
        for e in range(s+1,nt+1):
            if on[e-1]>.5:break
            n=e-s
            if (n not in (1,3,6,12) and e<nt and on[e]<.5):
                continue
            hi=hi0[:n].copy()
            lo=np.full(n,a[TM])
            prev_on=a[TU] if s==0 else on[s-1]
            prev_p=a[TP] if s==0 else p[s-1]
            next_on=on[e] if e<nt else 0.
            starts=1.-prev_on-next_on
            if prev_on>.5:
                hi[0]=min(hi[0],prev_p+r);lo[0]=max(lo[0],prev_p-r)
            else:
                hi[0]=min(hi[0],a[TS])
            if e<nt:
                if next_on>.5:
                    hi[-1]=min(hi[-1],p[e]+r);lo[-1]=max(lo[-1],p[e]-r)
                else:
                    hi[-1]=min(hi[-1],a[TD])
            # This is the cheap upper bound used by the non-learning comparator.
            upper=(tariff-a[TF])*dt*min(hi.sum(),budget)-a[TK]*starts
            if upper<=1.e-7 or np.min(hi-lo)<-1.e-8 or budget < lo.sum()-1.e-8:
                continue
            min0=np.min(hi-lo)
            mean0=np.mean(hi-lo)
            agg=hi.sum()
            lower=lo.sum()
            for h in range(1,n):
                lo[h]=max(lo[h],lo[h-1]-r)
                hi[h]=min(hi[h],hi[h-1]+r)
            for h in range(n-2,-1,-1):
                lo[h]=max(lo[h],lo[h+1]-r)
                hi[h]=min(hi[h],hi[h+1]+r)
            exact=0.
            if np.min(hi-lo)>=-1.e-8 and budget>=lo.sum()-1.e-8:
                exact=max(0.,(tariff-a[TF])*dt*min(hi.sum(),budget)-a[TK]*starts)
            items.append((float(s),float(e),upper,exact, min0, mean0,agg,lower,budget,
                          r,starts,tariff-a[TF],a[TK],np.mean(hi0[:n]),prev_on,next_on))
    return items


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    h=json.loads(opt.cohort.read_bytes())
    summary=[]
    for i,r in enumerate(h["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            memo=b.PathCache()
            data,c,q=b.base_plan(net,recipes,rank,ck,r,memo)
            q=b.extend(c,q,14,memo)
            t,_,_=b.apply_tree(c,q,False)
            q,_,_=b.policy(c,q,memo(c,14),memo(c,4),"bridge",t)
            x,f,g,credit=route_credit(q[2],q[4],c.topology,c.st,c.costs)
            root=int(c.topology[-1,0])
            rows=labels(x,q[5],c.st,c.costs,root,.9*credit)
            _,_,teacher,k=root_trial(x,q[5],c.st,c.costs,root,.9*credit,False)
            assert np.isclose(max((v[3] for v in rows),default=0.),teacher,atol=1.e-6,rtol=0.)
            row=dict(r,teacher_eur=float(teacher),intervals=rows,feature_schema=[
                "start","end","upper_eur","exact_eur","min_slack","mean_slack","sum_hi",
                "sum_lo","budget","ramp","start_delta","spread","startup","mean_headroom",
                "prev_on","next_on"])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        summary.append(row)
        print(i+1,len(row["intervals"]),round(row["teacher_eur"]),flush=True)
    rep=dict(cases=len(summary),candidates=sum(len(x["intervals"]) for x in summary),
             wins=sum(x["teacher_eur"]>1.e-7 for x in summary),
             positive=sum(v[3]>1.e-7 for x in summary for v in x["intervals"]),
             physical_top1_eur=sum(max(x["intervals"],key=lambda r:r[2])[3]
                                  for x in summary if x["intervals"]),
             oracle_eur=sum(x["teacher_eur"] for x in summary))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()