"""Use energy already scheduled for export to recover reachable unmet load."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_bridge_dr as shutdown
from .benchmark_native_dr_service import recover_service
from .benchmark_native_decoder import SL,T,U,DB,Q,PQ

@njit(cache=True,inline="always")
def clipmin(a,b,programmed):
    return max(0.,a-max(0.,a-b)) if programmed else min(a,b)

@njit(cache=True)
def divert(q0,f0,m0,topo,par,programmed):
    q,f,m=q0.copy(),f0.copy(),m0.copy()
    dt,voll,price=par[0],par[3],-par[2]
    moved=0.
    if voll<=price:
        return q,f,m,moved
    n,H=q[SL].shape
    below=np.empty(n);delivered=np.empty(n);reserve=np.empty(n)
    root=int(topo[n-1,0])
    assert topo[n-1,1]<0
    for h in range(H):
        if m[1,h]<=1.e-9:
            continue
        below[:]=np.maximum(0.,q[SL,:,h])
        reserve[:]=0.
        for r in range(n-1):
            k,p,l,sg,cap=topo[r]
            k,p,l=int(k),int(p),int(l)
            # sg is upward. Additional downward transfer has opposite sign.
            head=max(0.,cap+sg*f[l,h])
            reserve[k]=clipmin(below[k],head,programmed)
            below[p]+=reserve[k]
        amount=clipmin(m[1,h],below[root],programmed)
        if amount<=1.e-9:
            continue
        delivered[root]=amount
        for r in range(n-1,-1,-1):
            k,p,l,sg,cap=topo[r]
            k,p,l=int(k),int(p),int(l)
            if p>=0:
                x=clipmin(delivered[p],reserve[k],programmed)
                f[l,h]-=sg*x
                delivered[p]-=x
                delivered[k]=x
            local=clipmin(delivered[k],max(0.,q[SL,k,h]),programmed)
            q[SL,k,h]-=local
            delivered[k]-=local
        m[1,h]-=amount;moved+=dt*amount
    return q,f,m,moved

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=s.plan(net,recipes,rank,ck,r,"mixed");q,*_=s.apply(c,q,"cover",128)
        q,*_=shutdown.combined(c,q,64)
        q,*_=recover_service(c,q,8,True)
        builder=d.build_uc_model(data)
        rec=dict(r,base=dict(d.metrics(c,q,0.),audit=d.audit_physical(data,q,model=builder)))
        arr=[]
        for arm in (("clip","relu") if i%2==0 else ("relu","clip")):
            ts=[]
            for _ in range(5):
                t=perf_counter();x,f,m,u=divert(q[2],q[4],q[5],c.topology,c.costs,arm=="relu")
                ts.append(perf_counter()-t)
            ens=float(c.costs[0]*x[SL].sum())
            assert np.all(x[SL]<=q[2][SL]+1.e-8)
            assert np.array_equal(x[[T,U,DB,Q,PQ]],q[2][[T,U,DB,Q,PQ]])
            assert np.array_equal(m[0],q[5][0]) and abs(q[1]-ens-u)<1.e-6
            z=(q[0]-u*(c.costs[3]+c.costs[2]),ens,x,q[3],f,m)
            arr.append(z)
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),mwh=u,
                          audit=d.audit_physical(data,z,model=builder))
        assert all(np.allclose(arr[0][j],arr[1][j],rtol=0.,atol=1.e-8) for j in (2,4,5))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,round(rec["clip"]["mwh"],2),round(rec["clip"]["eur"]-rec["base"]["eur"]),flush=True)
    rep=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("base","clip","relu")))
    for a,b in (("clip","base"),("relu","clip")):
        rep[a+"__"+b]={}
        for k in ("eur","eur_excl_ens","ens","direct_co2_t","seconds","gross_exports"):
            z=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                  wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
