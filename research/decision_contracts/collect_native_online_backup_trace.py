"""Solver-free candidate traces for the preserved-plan online backup stage."""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
from numba import njit
import torch

from . import benchmark_native_shutdown_online_backup as b
from .collect_native_shutdown_refresh_trace import describe
from .benchmark_native_shutdown_dr_distill import trial
from .benchmark_native_decoder import T,U,SL,Q,PQ,DB
from .benchmark_native_coordinate import tb
from .benchmark_native_commit_route import room_path


@njit(cache=True)
def spare_at(cst,x,f,rd,ix,k,a,e):
    volume=minimum=0.
    for h in range(a,e):
        avail=0.
        for r in ix[k]:
            if r<0:
                break
            route=rd[r]
            j=int(route[0,0])
            if j==k or x[U,j,h]<.5:
                continue
            _,hi=tb(x,cst,j,h)
            avail+=max(0.,min(hi-x[T,j,h],room_path(f,route,h)))
        volume+=avail
        if h==a or avail<minimum:
            minimum=avail
    return volume,minimum


def features(c,q,e,rd,reach):
    k,a,end=e
    x=describe(c,q,e,reach)
    gross,mn=spare_at(c.st,q[2],q[4],*rd,k,a,end)
    return np.concatenate((x,np.log1p(np.asarray([gross,mn],dtype=np.float32))))


def trace(c,q):
    rd,rb=b.cover.prepare(c,14),b.cover.prepare(c,8)
    agenda=b.fwd.menu(c,q)
    z=q
    xs,ys,costs,vols=[],[],[],[]
    for _ in range(16):
        local=[]
        j=0
        while j<len(agenda) and len(local)<4:
            e=agenda[j]; k,a,end=e
            if np.all(z[2][U,k,a:end]>.5):
                local.append(e)
                j+=1
            else:
                agenda.pop(j)
        if not local:
            break
        reach=b.cover.renewable_cover(z[2],z[4],c.topology)
        for i,e in enumerate(local):
            x=features(c,z,e,rd,reach)
            plan,g,v=b.attempt(c,z,e,rd,rb)
            control,_=trial(c,z,e,rd,rb)
            if v>0.:
                assert np.array_equal(plan[2][SL],z[2][SL])
                assert np.array_equal(plan[2][[Q,PQ,DB],:,-1],z[2][[Q,PQ,DB],:,-1])
                assert np.isclose(control[0]-plan[0],g,rtol=1.e-9,atol=1.e-5)
            xs.append(x); ys.append(float(v>0.)); costs.append(float(g if v>0. else 0.)); vols.append(v)
            if i==0:
                successor=plan
        z=successor
        agenda.pop(0)
    return z,(np.asarray(xs,np.float32).reshape(-1,17),np.asarray(ys,np.float32),
              np.asarray(costs,np.float64),np.asarray(vols,np.float64))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("train","development","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model()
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
                data,c,q=b.cover.plan(net,recipes,rank,ck,r,"mixed")
                q,*_=b.cover.apply(c,q,"cover",128)
                q,_=b.bridge(c,q,4,64)
                q,_=b.bridge(c,q,8,64)
                z,(x,y,eur,mwh)=trace(c,q)
                ref,_=b.run(c,q,True,16)
                assert all(np.array_equal(a,b) for a,b in zip(z,ref))
                audit=b.d.audit_physical(data,z,model=b.d.build_uc_model(data))
                tmp=dst.with_suffix(".tmp.npz")
                np.savez_compressed(tmp,x=x,y=y,eur=eur,mwh=mwh,audit=audit)
                tmp.replace(dst)
            with np.load(dst) as m:
                stats.append((len(m["y"]),int(np.count_nonzero(m["y"])),float(m["eur"].sum()),
                              float(m["audit"])))
            print(name,i+1,stats[-1][:2],flush=True)
        summary[name]=dict(n=len(stats),rows=sum(s[0] for s in stats),positive=sum(s[1] for s in stats),
                           scenarios_with_positive=sum(s[1]>0 for s in stats),
                           max_audit=max(s[3] for s in stats))
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__=="__main__":
    main()
