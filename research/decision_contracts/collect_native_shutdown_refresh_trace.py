"""Solver-free teacher traces from the refreshed eight-link shutdown pass."""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as cover
from . import benchmark_native_shutdown_storage_bridge as fwd
from .benchmark_native_shutdown_bridge_reach import run as bridge
from .benchmark_native_shutdown_dr_distill import trial
from .benchmark_native_decoder import T,U,V,TP,TU,TF,TK,SL,DB,Q,PQ,DS,DX,DA,DM


def describe(c,q,action,reach=None):
    k,a,b=action
    x=q[2]
    h=x.shape[-1]
    left=float(c.st[k,TU] if a==0 else x[U,k,a-1])
    right=float(x[U,k,b] if b<h else 0.)
    # Programmed affine neuron for exact startup delta, at binary endpoints.
    delta_start=float(np.dot(np.array([1.,1.]),[left,right])-1.)
    native=(right-x[V,k,b] if b<h else 0.)-x[V,k,a:b].sum()
    assert abs(native-delta_start)<1.e-9, (action,left,right,native)
    if reach is None:
        reach=cover.renewable_cover(x,q[4],c.topology)
    avail=reach[k,a:b]
    p=x[T,k,a:b]
    deficit=np.maximum(0.,p-avail)
    dr=np.where(x[DX,k,a:b]>.0,0.,np.maximum(0.,c.dyn[k,a:b,5]-x[DS,k,a:b]))
    st=c.st[k]
    return np.array([a/h,(b-a)/h,left,right,delta_start,np.log1p(p.sum()),
                     np.log1p(deficit.sum()),np.log1p(deficit.max()),np.log1p(avail.sum()),
                     np.log1p(dr.sum()),np.log1p(max(0.,st[DM]-x[DA,k].sum())),
                     np.log1p(st[TF]),np.log1p(st[TK]),
                     np.log1p(max(0.,x[Q,k,a-1] if a>0 else 0.)),
                     np.log1p(max(0.,x[PQ,k,a-1] if a>0 else 0.))],dtype=np.float32)


def trace(c,q):
    first,_=bridge(c,q,4,64)
    rd,rb=cover.prepare(c,14),cover.prepare(c,8)
    z=first
    xs,ys,actions=[],[],[]
    for k,a,b in fwd.menu(c,first):
        if len(ys)>=64:
            break
        if not np.all(z[2][U,k,a:b]>.5):
            continue
        e=(k,a,b)
        xs.append(describe(c,z,e))
        actions.append(e)
        z,gain=trial(c,z,e,rd,rb)
        ys.append(float(gain))
    assert np.array_equal(first[2][SL],z[2][SL])
    assert np.array_equal(first[2][[DB,Q,PQ],:,-1],z[2][[DB,Q,PQ],:,-1])
    return first,z,np.asarray(xs,dtype=np.float32).reshape(-1,15),np.asarray(ys),np.asarray(actions,dtype=np.int64).reshape(-1,3)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("train","development","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    tr,dev=[json.loads(path.read_bytes())["test"] for path in (opt.train,opt.development)]
    assert not {r["scenario_id"] for r in tr} & {r["scenario_id"] for r in dev}
    summary={}
    for name,pool in (("train",tr),("dev",dev)):
        root=opt.out/name
        root.mkdir(exist_ok=True,parents=True)
        stats=[]
        for i,r in enumerate(pool):
            dst=root/(r["scenario_id"]+".npz")
            if not dst.exists():
                data,c,q=cover.plan(net,recipes,rank,ck,r,"mixed")
                q,*_=cover.apply(c,q,"cover",128)
                first,z,xx,y,e=trace(c,q)
                check,_=bridge(c,first,8,64)
                assert all(np.array_equal(a,b) for a,b in zip(z,check))
                assert np.isclose(first[0]-z[0],y.sum(),rtol=1.e-10,atol=1.e-5)
                model=d.build_uc_model(data)
                a0=d.audit_physical(data,first,model=model)
                a1=d.audit_physical(data,z,model=model)
                tmp=dst.with_suffix(".tmp.npz")
                np.savez_compressed(tmp,x=xx,y=y,edits=e,audit=max(a0,a1))
                tmp.replace(dst)
            with np.load(dst) as z:
                count=len(z["y"]); positive=int(np.count_nonzero(z["y"]>0.))
                stats.append((z["x"][:,4].copy(),z["y"].copy(),float(z["audit"])))
            print(name,i+1,count,positive,flush=True)
        categories={}
        s=np.concatenate([a[0] for a in stats])
        g=np.concatenate([a[1] for a in stats])
        for name2,v in (("block",-1),("edge",0),("split",1)):
            y=g[s==v]
            categories[name2]=dict(tested=len(y),accepted=int(np.sum(y>0.)),total_eur=float(y.sum()),
                                    positive_median_eur=float(np.median(y[y>0.])) if np.any(y>0.) else None)
        summary[name]=dict(cases=len(stats),tested=len(g),positive=int(np.count_nonzero(g>0.)),
                           max_audit=max(a[2] for a in stats),by_type=categories)
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__=="__main__":
    main()
