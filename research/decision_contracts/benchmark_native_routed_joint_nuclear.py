"""Matched single versus combined nuclear sources in ramp-safe boxes."""
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_routed_nuclear_commitment_dp as m
from .benchmark_native_export_nuclear import nuclear_headroom

EPS=1e-7
BUDGET=8
SOURCES=4

@njit(cache=True)
def offers(x,f,s,rr,k,chosen):
    nt=x.shape[2]
    amount=np.zeros((nt,len(chosen)))
    price=np.zeros(len(chosen))
    ff=f.copy()
    for i,ri in enumerate(chosen):
        path=rr[ri]
        j=int(path[0,0])
        price[i]=s[j,m.NK]
        for h in range(nt):
            if x[m.U,k,h]<=.5:
                continue
            used=np.sum(amount[h,:i])
            val=max(0.,min(x[m.T,k,h]-used,nuclear_headroom(x,s,j,h),m.room_path(ff,path,h)))
            amount[h,i]=val
            m.send_path(ff,path,h,val)
    return amount,price

@njit(cache=True)
def cost(shares,prices,quantity):
    c=0.
    for i,v in enumerate(shares):
        take=min(v,quantity)
        c+=take*prices[i]
        quantity-=take
    return c

@njit(cache=True)
def schedule(old,on,amount,price,s,dt):
    H=len(old);W=13
    out=np.full((H,W),-1.)
    mask=np.zeros((H,W),np.bool_)
    val=np.full((H,W),np.inf)
    before=np.full((H,W),-1)
    for h in range(H):
        out[h,0]=old[h];mask[h,0]=on[h]>.5
        if mask[h,0]:
            available=amount[h].sum()
            g=max(0.,min(available,old[h]-s[m.TM]))
            for i in range(1,W-1):
                out[h,i]=old[h]-g*i/(W-2)
                mask[h,i]=True
            if available>=old[h]-EPS:
                out[h,W-1]=0.
        for i in range(W):
            p=out[h,i]
            if p<0.:continue
            u=mask[h,i]
            d=old[h]-p
            local=dt*(cost(amount[h],price,d)-s[m.TF]*d)
            for j in range(1 if h==0 else W):
                bp=s[m.TP] if h==0 else out[h-1,j]
                if bp<0.:continue
                bu=(s[m.TU]>.5) if h==0 else mask[h-1,j]
                if u and bu and abs(p-bp)>s[m.TR]+EPS:continue
                if u and not bu and p>s[m.TS]+EPS:continue
                if not u and bu and bp>s[m.TD]+EPS:continue
                v=local+(s[m.TK] if u and not bu else 0.)+(0. if h==0 else val[h-1,j])
                if v<val[h,i]-1.e-9:
                    val[h,i]=v;before[h,i]=j
    i=np.argmin(val[-1])
    if not np.isfinite(val[-1,i]):return old.copy(),on.copy()
    p=old.copy();u=on.copy()
    for h in range(H-1,-1,-1):
        p[h]=out[h,i];u[h]=mask[h,i];i=before[h,i]
    return p,u

def run(c,p,paths,arm):
    rr,ix=paths
    candidates=sorted(m.priorities(p[2],p[4],c.st,rr,ix))
    by={}
    for _,k,ri in candidates:
        if k not in by and len(by)>=BUDGET:continue
        queue=by.setdefault(k,[])
        if len(queue)<SOURCES:queue.append(ri)
    if arm=="pair":
        zz,info=m.run(c,p,"onoff",paths,BUDGET)
        return zz,info["accepted"],info["off"],info["checks"]
    gain=0.;moves=0;off=0;checks=0
    x=p[2].copy();f=p[4].copy()
    for k,routes in by.items():
        # Both box variants consider the same initial survey and unit order.
        if arm=="single":
            routes=routes[:1]
        routes=np.array(sorted(routes,key=lambda q:c.st[int(rr[q,0,0]),m.NK]),dtype=np.int64)
        checks+=len(routes)
        a,b=offers(x,f,c.st,rr,k,routes)
        target,mask=schedule(x[m.T,k],x[m.U,k],a,b,c.st[k],c.costs[0])
        starts=(mask>.5)&~np.r_[c.st[k,m.TU]>.5,mask[:-1]>.5]
        pdelta=x[m.T,k]-target
        change=sum(cost(a[h],b,d) for h,d in enumerate(pdelta))
        net=(pdelta.sum()*c.st[k,m.TF]-change)*c.costs[0]+c.st[k,m.TK]*(x[m.V,k].sum()-starts.sum())
        if net<=EPS or pdelta.sum()<=EPS:continue
        moves+=1;gain+=net
        off+=int(np.sum((x[m.U,k]>.5)&(mask<.5)))
        x[m.T,k]=target;x[m.U,k]=mask;x[m.V,k]=starts
        for h,d in enumerate(pdelta):
            for i,ri in enumerate(routes):
                take=min(d,a[h,i]);d-=take
                if take<=0.:continue
                path=rr[ri];j=int(path[0,0])
                x[m.N,j,h]+=take;m.send_path(f,path,h,take)
            assert d<=EPS
    return (p[0]-gain,p[1],x,p[3],f,p[5]),moves,off,checks

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(exist_ok=True,parents=True)
    ck=torch.load(opt.checkpoint,weights_only=True); torch.set_num_threads(1)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    cohort=json.loads(opt.cohort.read_bytes())["test"]
    protocol=dict(ids=[p["scenario_id"] for p in cohort],sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget=BUDGET,sources=SOURCES,depth=14)
    conf=opt.out/"protocol.json"
    if conf.exists():assert json.loads(conf.read_bytes())==protocol
    else:conf.write_text(json.dumps(protocol))
    rows=[]; arms=("base","pair","single","joint")
    for i,it in enumerate(cohort):
        uid=it["scenario_id"];dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};ts={arm:[] for arm in arms}
            for repeat in range(3):
                j=(i+repeat)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter()
                    data,c,p,*_=m.build(net,recipes,rank,ck,dict(file=it["path"],uuid=uid),[],m.CAP)
                    p=m.finish(c,p);p,_=m.apply_bounded(c,p,[0.,100.,500.,2000.])
                    paths=m.prepare(c,14)
                    zz,num,off,checks=(p,0,0,0) if arm=="base" else run(c,p,paths,arm)
                    assert np.array_equal(zz[2][m.SL],p[2][m.SL])
                    v=m.a.verify(data,c,zz)
                    ts[arm].append(perf_counter()-t)
                    row[arm]=dict(v,accepted=num,off=off,checks=checks)
            for k,tm in ts.items():row[k]["seconds"]=median(tm[1:])
            assert all(row[k]["eur"]<=row["base"]["eur"]+1.e-5 for k in arms[1:])
            assert all(row[k]["direct_co2_t"]<=row["base"]["direct_co2_t"]+1.e-5 for k in arms[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["base"]["eur"]),row[k]["off"]) for k in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("joint","single"),("joint","pair"),("joint","base"),("single","base")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","checks","accepted","off"):
            v=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
