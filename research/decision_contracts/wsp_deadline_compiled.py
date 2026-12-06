"""Measure deadlines for exact authored network and staged deterministic controls."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from .coupled_anticipatory import neutral
from .coupled_grid import validate
from .coupled_multicycle import options_plan
from .coupled_pilot import scenarios
from .coupled_reserve_headroom import transfer_grid
from .wsp_compiled import compile_weights, plain, merit_plan, scores
from .wsp_exact_thermal import programmed_plan, write_thermal


def run(seed,n,repeat):
    g=transfer_grid(2)
    xs=scenarios(2,8,n,np.random.SeedSequence(seed),"wsp_deadline")
    h,w=compile_weights(g,8),write_thermal(g,8)
    def nn(x):
        start=perf_counter_ns()
        q=programmed_plan(g,x,h,w)
        return (perf_counter_ns()-start)/1e6,q
    def rules(x):
        start=perf_counter_ns()
        q=plain(g,x,True)
        path=[((perf_counter_ns()-start)/1e6,q)]
        score=np.asarray(scores(g,q)[:3])
        for fn in (merit_plan, lambda g,x:options_plan(g,x,neutral(g,x),(1,8,1.),fixed_anchor_commitment=True)):
            v=fn(g,x)
            s=np.asarray(scores(g,v)[:3])
            if s[0]<score[0]-1.e-7 and np.all(s[1:]<=score[1:]+1.e-7):
                q,score=v,s
            path.append(((perf_counter_ns()-start)/1e6,q))
        return path
    for x in xs[:4]:
        nn(x)
        rules(x)
    nt=[];ht=[];nq=[];hq=[]
    for x in xs:
        a=[];b=[]
        for j in range(repeat):
            if j%2:
                p=rules(x)
                s,q=nn(x)
            else:
                s,q=nn(x)
                p=rules(x)
            a.append(s)
            b.append([t for t,q in p])
            if j==0:
                assert validate(g,x,q) and all(validate(g,x,v) for _,v in p)
                nq.append(scores(g,q)[:3])
                hq.append([scores(g,v)[:3] for _,v in p])
        nt.append(a);ht.append(b)
    nt,ht,nq,hq=map(np.asarray,(nt,ht,nq,hq))
    summary={}
    for ms in (.25,.5,.75,1.,2.,3.,5.,12.,20.):
        ni=nt<=ms
        hi=(ht<=ms).sum(2)-1
        a,b=np.nonzero(ni&(hi>=0))
        v=nq[a]-hq[a,hi[a,b]]
        summary[ms]=dict(network_completion=float(ni.mean()),rule_completion=float((hi>=0).mean()),
                         paired_trials=len(v),distinct_days=len(set(a)),
                         network_minus_rule=None if not len(v) else v.mean(0).tolist(),
                         better=None if not len(v) else int((v[:,0]<-1.e-7).sum()),
                         worse=None if not len(v) else int((v[:,0]>1.e-7).sum()))
    return dict(seed=seed,n=n,repeat=repeat,order=["cost","reserve_deficit","backup"],
                network_ms=np.percentile(nt,[50,95]).tolist(),
                rule_ms=np.percentile(ht,[50,95],axis=(0,1)).T.tolist(),
                deadlines=summary,raw=dict(network_time=nt.tolist(),rule_time=ht.tolist(),
                                           network_quality=nq.tolist(),rule_quality=hq.tolist()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--repeat",type=int,default=3)
    a=p.parse_args()
    res=[run(s,a.n,a.repeat) for s in [834453,436781]]
    a.out.write_text(json.dumps(res,indent=2),encoding="utf-8")
    print(json.dumps([{k:v for k,v in row.items() if k!="raw"} for row in res]),flush=True)

