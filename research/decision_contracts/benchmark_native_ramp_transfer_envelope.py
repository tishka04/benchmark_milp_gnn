"""Whole-day signed ramp envelopes for power transfers between two generators."""
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch

from .benchmark_native_ramp_adjacent_pair_budget import a,build,CAP,finish,apply_bounded,prepare,room_path,send_path
from .benchmark_native_decoder import T,U,N,TM,TR,TP,TU,TF,NC,NK,SL

EPS=1.e-7

@njit(cache=True,inline="always")
def low(a,b,programmed):
    return a-max(0.,a-b) if programmed else min(a,b)

@njit(cache=True)
def envelope(x,f,st,path,k,j,mode):
    # For equal market prices at all times, positive fossil replacement
    # benefits every hour. Find componentwise largest feasible transfer.
    H=x.shape[2];out=np.zeros(H)
    hi_diff=np.empty(H-1);lo_diff=np.empty(H-1)
    nr=.5*st[j,NC]
    for h in range(H):
        if x[U,k,h]>.5:
            out[h]=max(0.,min(x[T,k,h]-st[k,TM],st[j,NC]-x[N,j,h],room_path(f,path,h)))
    if st[k,TU]>.5 and x[U,k,0]>.5:
        out[0]=min(out[0],max(0.,x[T,k,0]-st[k,TP]+st[k,TR]))
    for h in range(H-1):
        dn=x[N,j,h+1]-x[N,j,h]
        lo,hi=-nr-dn,nr-dn
        if x[U,k,h]>.5 and x[U,k,h+1]>.5:
            dt=x[T,k,h+1]-x[T,k,h]
            lo=max(lo,dt-st[k,TR]);hi=min(hi,dt+st[k,TR])
        lo_diff[h]=min(lo,0.);hi_diff[h]=max(hi,0.)
    if mode==0:
        # Nonnegative boxes independently safe for any choice of amounts:
        # upper transfer at h+1 with zero at h must be <= hi, and vice versa.
        for h in range(H-1):
            out[h]=min(out[h],-lo_diff[h]);out[h+1]=min(out[h+1],hi_diff[h])
    else:
        for h in range(H-1):
            out[h+1]=low(out[h+1],out[h]+hi_diff[h],mode==2)
        for h in range(H-2,-1,-1):
            out[h]=low(out[h],out[h+1]-lo_diff[h],mode==2)
    return out

@njit(cache=True)
def offers(x,f,st,rr,ix,mode):
    vals=[]
    ks=[]
    rs=[]
    for k in range(len(st)):
        if not np.any(x[U,k]>.5):continue
        for ri in ix[k]:
            if ri<0:break
            path=rr[ri];j=int(path[0,0])
            gain=st[k,TF]-st[j,NK]
            if st[j,NC]<=EPS or gain<=EPS:continue
            u=envelope(x,f,st,path,k,j,mode)
            v=u.sum()*gain
            if v<=EPS:continue
            vals.append(v);ks.append(k);rs.append(ri)
    return vals,ks,rs

def run(c,p,arm,paths,budget):
    x=p[2].copy();f=p[4].copy()
    rr,ix=paths
    vals,ks,rs=offers(x,f,c.st,rr,ix,arm)
    keys=sorted(range(len(vals)),key=lambda i:(-round(vals[i],6),ks[i],rs[i]))[:budget]
    gain=0.;shift=0.;accepted=0
    for i in keys:
        k,ri=ks[i],rs[i]
        path=rr[ri];j=int(path[0,0])
        cap=envelope(x,f,c.st,path,k,j,arm)
        if cap.sum()<=EPS:continue
        x[T,k]-=cap;x[N,j]+=cap
        for h in np.flatnonzero(cap>0.):send_path(f,path,int(h),cap[h])
        change=cap.sum()*c.costs[0]
        shift+=change;gain+=change*(c.st[k,TF]-c.st[j,NK]);accepted+=1
    return (p[0]-gain,p[1],x,p[3],f,p[5]),dict(offers=len(vals),checks=len(keys),accepted=accepted,mwh=shift)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    ck=torch.load(opt.checkpoint,weights_only=True)
    torch.set_num_threads(1)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=a.d.get_models()
    cohort=json.loads(opt.cohort.read_bytes())["test"]
    protocol=dict(ids=[p["scenario_id"] for p in cohort],sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget=8,depth=14)
    conf=opt.out/"protocol.json"
    if conf.exists():assert json.loads(conf.read_bytes())==protocol
    else:conf.write_text(json.dumps(protocol))
    rows=[]
    arms=("base","box","envelope","fixed")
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
                    data,c,p,*_=build(net,recipes,rank,ck,dict(file=it["path"],uuid=uid),[],CAP)
                    p=finish(c,p)
                    p,_=apply_bounded(c,p,[0.,100.,500.,2000.])
                    paths=prepare(c,protocol["depth"])
                    zz,info=(p,dict(offers=0,checks=0,accepted=0,mwh=0.)) if arm=="base" else run(c,p,arms.index(arm)-1,paths,protocol["budget"])
                    assert np.array_equal(zz[2][SL],p[2][SL])
                    m=a.verify(data,c,zz)
                    ts[arm].append(perf_counter()-t)
                    row[arm]=dict(m,**info)
            for k,tm in ts.items():row[k]["seconds"]=median(tm[1:])
            assert all(row[k]["eur"]<=row["base"]["eur"]+1.e-5 for k in arms[1:])
            assert all(row[k]["direct_co2_t"]<=row["base"]["direct_co2_t"]+1.e-5 for k in arms[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["base"]["eur"]),row[k]["accepted"]) for k in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("envelope","box"),("envelope","base"),("fixed","envelope")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","mwh","checks","offers","accepted"):
            v=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
