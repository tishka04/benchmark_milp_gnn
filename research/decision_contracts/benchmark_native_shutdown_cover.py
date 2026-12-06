"""Tree-cut-screened thermal shutdown proposals, audited at fixed hourly service."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_final_latency import plan
from .benchmark_native_commit_route import attempt_path
from .benchmark_native_commit_prune import candidate_list
from .benchmark_native_storage_thermal import prepare
from .benchmark_native_decoder import T,U,V,TM,TF,TK,TD,TS,TP,TU,SL,O,WW,SW

@njit(cache=True)
def renewable_cover(x,f,topo):
    # For each sink independently, exact routable unused supply on the tree.
    spare=np.maximum(0.,x[WW]+x[SW]+x[O])
    local=spare.copy()
    up=np.zeros_like(spare)
    down=np.zeros_like(spare)
    for k in range(len(topo)):
        j,p,l,sg,cap=topo[k];j,p,l=int(j),int(p),int(l)
        if p<0:continue
        for h in range(x.shape[2]):
            up[j,h]=min(local[j,h],max(0.,cap-sg*f[l,h]))
            local[p,h]+=up[j,h]
    for k in range(len(topo)-1,-1,-1):
        j,p,l,sg,cap=topo[k];j,p,l=int(j),int(p),int(l)
        if p<0:continue
        for h in range(x.shape[2]):
            down[j,h]=min(max(0.,local[p,h]+down[p,h]-up[j,h]),max(0.,cap+sg*f[l,h]))
    return local+down

def candidates(c,q,cover):
    x=q[2]
    selected=set()
    for k in range(len(c.st)):
        feasible=(x[U,k]>.5)&(cover[k]>=x[T,k]-1.e-7)
        lo=np.flatnonzero(feasible & ~np.r_[False,feasible[:-1]])
        hi=np.flatnonzero(feasible & ~np.r_[feasible[1:],False])+1
        for l,r in zip(lo,hi):
            for a in range(l,r):
                prev=c.st[k,TP] if a==0 else x[T,k,a-1]
                onprev=c.st[k,TU] if a==0 else x[U,k,a-1]
                if prev>c.st[k,TD]*onprev+1.e-8:continue
                for b in range(a+1,r+1):
                    if b==x.shape[2] or x[T,k,b]<=c.st[k,TS]*x[U,k,b]+1.e-8:
                        selected.add((k,a,b))
    def score(kr):
        k,a,b=kr
        startup_removed=x[V,k,a:b].sum()
        startup_added=0. if b==x.shape[2] else x[U,k,b]-x[V,k,b]
        merits=c.st[k,TF]*x[T,k,a:b].sum()+c.st[k,TK]*(startup_removed-startup_added)
        return -merits,k,a,b
    return sorted(selected,key=score)

def apply(c,base,arm,cap):
    cov=renewable_cover(base[2],base[4],c.topology) if arm=="cover" else None
    rr,ix=prepare(c,14)
    menu=candidates(c,base,cov) if cov is not None else candidate_list(c,base[2],True)
    q,f=base[2],base[4]
    delta=0.;moves=0;attempts=0
    for k,a,b in menu[:cap]:
        if not np.all(q[U,k,a:b]>.5):continue
        u,v=q.copy(),f.copy()
        ok,g=attempt_path(u,v,k,a,b,c.st,c.costs,rr,ix)
        attempts+=1
        if ok and u[T].sum()<=q[T].sum()+1.e-7:
            q,f=u,v
            delta+=g;moves+=1
    return (base[0]+delta,base[1],q,base[3],f,base[5]),moves,attempts,len(menu)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for n in ("cohort","checkpoint","out"):
        a.add_argument("--"+n,type=Path,required=True)
    a.add_argument("--cap",type=int,default=128)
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
        data,c,q=plan(net,recipes,rank,ck,r,"mixed")
        model=d.build_uc_model(data)
        _,_,initial=plan(net,recipes,rank,ck,r,"initial")
        rec=dict(r,initial=d.metrics(c,initial,0.))
        rec["base"]=dict(d.metrics(c,q,0.),floor_mwh=float((q[2][U]*c.st[:,TM,None]).sum()),
                         moves=0,audit=d.audit_physical(data,q,model=model))
        for arm in (("cost","cover") if i%2==0 else ("cover","cost")):
            times=[]
            for _ in range(4):
                t=perf_counter()
                z,moves,attempts,eligible=apply(c,q,arm,opt.cap)
                times.append(perf_counter()-t)
            assert np.array_equal(q[2][SL],z[2][SL])
            rec[arm]=dict(d.metrics(c,z,float(np.median(times[1:]))),moves=moves,attempts=attempts,eligible=eligible,
                          floor_mwh=float((z[2][U]*c.st[:,TM,None]).sum()),
                          audit=d.audit_physical(data,z,model=model))
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print(i+1,[(a,rec[a]["moves"],round(rec[a]["eur"]-rec["base"]["eur"])) for a in ("cost","cover")],flush=True)
        rows.append(rec)
    rep={"n":len(rows),"cap":opt.cap,"max_audit":max(r[a]["audit"] for r in rows for a in ("base","cost","cover"))}
    for a,b in (("cost","base"),("cover","base"),("cover","cost")):
        ab=rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","floor_mwh"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            ab[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                       wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
