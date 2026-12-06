"""Route unused current electricity to real unserved loads by fixed tree arithmetic."""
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
from .benchmark_native_decoder import SL,T,U,DB,Q,PQ,O,WW,SW,WI,SO

@njit(cache=True,inline="always")
def clipmin(a,b,programmed):
    return max(0.,a-max(0.,a-b)) if programmed else min(a,b)

@njit(cache=True)
def route_service(q0,f0,topo,par,programmed):
    q,f=q0.copy(),f0.copy()
    n,nt=q[SL].shape
    down=np.empty(n);up=np.empty(n);exchange=np.empty(n)
    request=np.empty(n);sell=np.empty(n);buy=np.empty(n)
    gain=0.;moves=0.
    dt,voll,spill,over=par[0],par[3],par[4],par[6]
    for h in range(nt):
        down[:]=np.maximum(0.,q[SL,:,h])
        up[:]=np.maximum(0.,q[O,:,h])+np.maximum(0.,q[WW,:,h])+np.maximum(0.,q[SW,:,h])
        for r in range(n-1):
            k,p,l,sg,cap=topo[r];k,p,l=int(k),int(p),int(l)
            flow=sg*f[l,h]
            lo=-max(0.,cap+flow);hi=max(0.,cap-flow)
            e=up[k]-down[k]
            if programmed:
                e=lo+max(0.,e-lo)-max(0.,e-hi)
            else:
                e=min(hi,max(lo,e))
            exchange[k]=e
            up[p]+=max(0.,e);down[p]+=max(0.,-e)
        for r in range(n-1,-1,-1):
            k,p,l,sg,cap=topo[r];k,p,l=int(k),int(p),int(l)
            if p<0:
                request[k]=0.
            else:
                e=exchange[k]
                a=clipmin(sell[p],max(0.,e),programmed)
                b=clipmin(buy[p],max(0.,-e),programmed)
                sell[p]=max(0.,sell[p]-a);buy[p]=max(0.,buy[p]-b)
                request[k]=a-b
                f[l,h]+=sg*request[k]
            a=clipmin(up[k],max(0.,down[k]+request[k]),programmed)
            b=max(0.,a-request[k])
            use_o=clipmin(a,max(0.,q[O,k,h]),programmed)
            use_w=clipmin(max(0.,a-use_o),max(0.,q[WW,k,h]),programmed)
            use_s=clipmin(max(0.,a-use_o-use_w),max(0.,q[SW,k,h]),programmed)
            serve=clipmin(b,max(0.,q[SL,k,h]),programmed)
            q[O,k,h]-=use_o
            q[WW,k,h]-=use_w;q[WI,k,h]+=use_w
            q[SW,k,h]-=use_s;q[SO,k,h]+=use_s
            q[SL,k,h]-=serve
            sell[k]=max(0.,a-use_o-use_w-use_s)
            buy[k]=max(0.,b-serve)
            gain+=dt*(voll*serve+over*use_o+spill*(use_w+use_s))
            moves+=dt*serve
    return q,f,gain,moves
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
                t=perf_counter();x,f,g,u=route_service(q[2],q[4],c.topology,c.costs,arm=="relu")
                ts.append(perf_counter()-t)
            ens=float(c.costs[0]*x[SL].sum())
            assert np.all(x[SL]<=q[2][SL]+1.e-8)
            assert np.array_equal(x[[T,U,DB,Q,PQ]],q[2][[T,U,DB,Q,PQ]])
            assert abs(q[1]-ens-u)<1.e-6
            z=(q[0]-g,ens,x,q[3],f,q[5])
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
