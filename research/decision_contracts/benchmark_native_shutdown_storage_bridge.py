"""Supply an otherwise infeasible thermal shutdown through a verified storage bridge."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from .benchmark_native_storage_residual import bridge4
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_decoder import T,U,V,TF,TK,TD,TS,TP,TU,SL,O,WW,SW,WI,SO,Q,PQ

EPS=1.e-8

@njit(cache=True)
def direct_prefix(x0,f0,st,par,rr,ix,k,a,b):
    if not np.all(x0[U,k,a:b]>.5):
        return False,x0,f0,0.,0.
    old=st[k,TP] if a==0 else x0[T,k,a-1]
    on=st[k,TU] if a==0 else x0[U,k,a-1]
    if old>st[k,TD]*on+1.e-8:
        return False,x0,f0,0.,0.
    if b<x0.shape[2] and x0[T,k,b]>st[k,TS]*x0[U,k,b]+1.e-8:
        return False,x0,f0,0.,0.
    x,f=x0.copy(),f0.copy()
    # Temporary balancing ledger. Actual service is restored before acceptance.
    x[SL,:,:]=0.
    saving=st[k,TK]*x[V,k,a:b].sum()
    if b<x.shape[2]:
        saving-=st[k,TK]*(x[U,k,b]-x[V,k,b])
        x[V,k,b]=x[U,k,b]
    unmet=0.
    dt=par[0]
    for h in range(a,b):
        left=x[T,k,h]
        saving+=dt*st[k,TF]*left
        x[U,k,h]=0.;x[V,k,h]=0.;x[T,k,h]=0.
        for ri in ix[k]:
            if ri<0 or left<=1.e-10:break
            path=rr[ri];j=int(path[0,0])
            room=max(0.,room_path(f,path,h))
            for source in (O,WW,SW):
                use=min(left,x[source,j,h],room)
                if use<=1.e-10:continue
                x[source,j,h]-=use
                if source==WW:x[WI,j,h]+=use
                if source==SW:x[SO,j,h]+=use
                send_path(f,path,h,use)
                saving+=dt*use*(par[6] if source==O else par[4])
                left-=use;room-=use
        x[SL,k,h]=max(0.,left)
        unmet+=max(0.,left)
    return True,x,f,saving,unmet

def menu(c,q):
    x=q[2]
    cover=s.renewable_cover(x,q[4],c.topology)
    ranges=set()
    for k in range(len(c.st)):
        u=x[U,k]>.5
        lows=np.flatnonzero(u & ~np.r_[False,u[:-1]])
        highs=np.flatnonzero(u & ~np.r_[u[1:],False])+1
        for a,b in zip(lows,highs):
            ranges.add((k,a,b))
            for h in range(a,b):
                for w in (1,3,6):
                    if h+w<=b:ranges.add((k,h,h+w))
    ranked=[]
    for k,a,b in ranges:
        old=c.st[k,TP] if a==0 else x[T,k,a-1]
        on=c.st[k,TU] if a==0 else x[U,k,a-1]
        if old>c.st[k,TD]*on+EPS:continue
        if b<x.shape[2] and x[T,k,b]>c.st[k,TS]*x[U,k,b]+EPS:continue
        p=x[T,k,a:b]
        total=p.sum()
        if total<.05:continue
        missing=float(np.maximum(0.,p-cover[k,a:b]).sum())
        if missing>.35*total:continue
        if a==0 and cover[k,0]+EPS<x[T,k,0]:continue
        startup=c.st[k,TK]*(x[V,k,a:b].sum()-(0 if b==x.shape[2] else x[U,k,b]-x[V,k,b]))
        ranked.append((-(c.st[k,TF]*total+startup)*(1-missing/total),k,a,b))
    return [(k,a,b) for _,k,a,b in sorted(ranked)]

def optimize(c,q,arm,cap):
    rd,id0=s.prepare(c,14)
    rb,ib=s.prepare(c,4)
    proposals=menu(c,q)
    z=q; moves=0; repaired=0; attempts=0
    for k,a,b in proposals[:cap]:
        ok,x,f,g,miss=direct_prefix(z[2],z[4],c.st,c.costs,rd,id0,k,a,b)
        if not ok:continue
        attempts+=1
        if miss>EPS:
            if arm!="bridge":continue
            target=x[SL]>EPS
            x,f,credit,km=bridge4(x,f,c.st,c.costs,rb,ib,True,target)
            if np.max(x[SL])>EPS:continue
            g+=credit-c.costs[3]*(miss-x[SL].sum())*c.costs[0]
        if g<=EPS:continue
        x[SL]=z[2][SL]
        if not np.array_equal(x[Q,:,-1],z[2][Q,:,-1]) or not np.array_equal(x[PQ,:,-1],z[2][PQ,:,-1]):
            raise AssertionError("Terminal storage changed")
        z=(z[0]-g,z[1],x,z[3],f,z[5])
        moves+=1
        repaired+=int(miss>EPS)
    return z,moves,repaired,attempts

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for n in ("cohort","checkpoint","out"):
        a.add_argument("--"+n,type=Path,required=True)
    a.add_argument("--cap",type=int,default=32)
    opt=a.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        sid=r["scenario_id"]
        dst=opt.out/(sid+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=s.plan(net,recipes,rank,ck,r,"mixed")
        q,*_=s.apply(c,q,"cover",128)
        model=d.build_uc_model(data)
        rec=dict(r)
        rec["base"]=dict(d.metrics(c,q,0.),moves=0,repaired=0,audit=d.audit_physical(data,q,model=model))
        for arm in (("direct","bridge") if i%2==0 else ("bridge","direct")):
            ts=[]
            for _ in range(4):
                t=perf_counter()
                z,m,br,nt=optimize(c,q,arm,opt.cap)
                ts.append(perf_counter()-t)
            assert np.array_equal(q[2][SL],z[2][SL])
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),moves=m,repaired=br,attempts=nt,
                          audit=d.audit_physical(data,z,model=model))
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print(i+1,[(a,rec[a]["moves"],rec[a]["repaired"],round(rec[a]["eur"]-rec["base"]["eur"])) for a in ("direct","bridge")],flush=True)
        rows.append(rec)
    rep={"n":len(rows),"cap":opt.cap,"max_audit":max(r[a]["audit"] for r in rows for a in ("base","direct","bridge")),
         "bridged_cases":sum(r["bridge"]["repaired"]>0 for r in rows)}
    for a,b in (("direct","base"),("bridge","base"),("bridge","direct")):
        ab=rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            ab[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                       wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
