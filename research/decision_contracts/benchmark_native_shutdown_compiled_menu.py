"""Compile the fixed shutdown menu; no change to physical ordering or trials."""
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
from . import benchmark_native_shutdown_storage_bridge as fwd
from . import benchmark_native_shutdown_bridge_dr as dr
from .benchmark_native_shutdown_dr_distill import trial
from .benchmark_native_decoder import T,U,V,TF,TK,TD,TS,TP,TU,SL

@njit(cache=True)
def encoded_menu(x,f,st,topo):
    reach=s.renewable_cover(x,f,topo)
    nz,nt=x[T].shape
    rows=np.empty((4*nz*nt,3),np.int64)
    score=np.empty(4*nz*nt)
    n=0
    eps=1.e-8
    for k in range(nz):
        end=0
        for a in range(nt):
            if x[U,k,a]<=.5:
                continue
            start=(a==0 or x[U,k,a-1]<=.5)
            if start:
                end=a+1
                while end<nt and x[U,k,end]>.5:
                    end+=1
            prev=st[k,TP] if a==0 else x[T,k,a-1]
            on=st[k,TU] if a==0 else x[U,k,a-1]
            if prev>st[k,TD]*on+eps:
                continue
            if a==0 and reach[k,0]+eps<x[T,k,0]:
                continue
            total=0.;missing=0.;starts=0.
            for b in range(a+1,end+1):
                h=b-1
                p=x[T,k,h]
                total+=p;missing+=max(0.,p-reach[k,h]);starts+=x[V,k,h]
                w=b-a
                if w!=1 and w!=3 and w!=6 and not (start and b==end):
                    continue
                if b<nt and x[T,k,b]>st[k,TS]*x[U,k,b]+eps:
                    continue
                if total<.05 or missing>.35*total:
                    continue
                startup=st[k,TK]*(starts-(0. if b==nt else x[U,k,b]-x[V,k,b]))
                rows[n,0]=k;rows[n,1]=a;rows[n,2]=b
                score[n]=-(st[k,TF]*total+startup)*(1.-missing/total)
                n+=1
    order=np.argsort(score[:n],kind="mergesort")
    return rows[order]

def compiled(c,q,cap):
    rd,rb=s.prepare(c,14),s.prepare(c,4)
    proposals=encoded_menu(q[2],q[4],c.st,c.topology)
    z=q;checks=0;m=0
    for k,a,b in proposals:
        if checks>=cap:
            break
        if not np.all(z[2][U,k,a:b]>.5):
            continue
        z,g=trial(c,z,(k,a,b),rd,rb)
        checks+=1
        m+=int(g>0)
    return z,m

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
        slow=np.array(fwd.menu(c,q),dtype=np.int64).reshape(-1,3)
        new=encoded_menu(q[2],q[4],c.st,c.topology)
        builder=d.build_uc_model(data)
        rec=dict(r,same_menu=bool(np.array_equal(slow,new)),n_menu=len(slow))
        funcs={"original64":lambda:dr.combined(c,q,64),"compiled64":lambda:compiled(c,q,64)}
        check={}
        for arm in (("original64","compiled64") if i%2==0 else ("compiled64","original64")):
            ts=[]
            for _ in range(5):
                t=perf_counter();z,*_=funcs[arm]();ts.append(perf_counter()-t)
            assert np.array_equal(q[2][SL],z[2][SL])
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),audit=d.audit_physical(data,z,model=builder))
            check[arm]=z
        z,w=check["original64"],check["compiled64"]
        rec["same_arrays"]=bool(all(np.array_equal(z[j],w[j]) for j in (2,3,4,5)))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,rec["same_menu"],rec["same_arrays"],round(rec["compiled64"]["seconds"]*1000,3),flush=True)
    rep=dict(n=len(rows),same_menu=sum(r["same_menu"] for r in rows),
             same_arrays=sum(r["same_arrays"] for r in rows),
             max_audit=max(r[a]["audit"] for r in rows for a in ("original64","compiled64")))
    for k in ("eur","ens","direct_co2_t","seconds"):
        delta=np.array([r["compiled64"][k]-r["original64"][k] for r in rows])
        rep[k]=dict(med=float(np.median(delta)),p90=float(np.quantile(delta,.90)),
                    wins=int((delta< -1.e-6).sum()),losses=int((delta>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
