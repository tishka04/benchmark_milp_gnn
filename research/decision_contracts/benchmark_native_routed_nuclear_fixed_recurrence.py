"""Joint full-day fossil status and routed nuclear replacement on a signed tree."""
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch

from .benchmark_native_ramp_adjacent_pair_budget import a,build,CAP,finish,apply_bounded,prepare,room_path,send_path
from .benchmark_native_decoder import T,U,V,N,TM,TR,TS,TD,TP,TU,TF,TK,NC,NK,SL
EPS=1.e-7

@njit(cache=True)
def unit_swap(x,f,st,path,k,j,dt,allow_off):
    H=x.shape[2];W=13
    pa=x[T,k];na=x[N,j];u0=x[U,k]
    pv=np.full((H,W),-1.)
    dv=np.full((H,W),-1.)
    u=np.zeros((H,W),np.bool_)
    val=np.full((H,W),np.inf)
    before=np.full((H,W),-1)
    nr=.5*st[j,NC]
    for h in range(H):
        pv[h,0]=pa[h];dv[h,0]=0.;u[h,0]=u0[h]>.5
        room=max(0.,min(st[j,NC]-na[h],room_path(f,path,h)))
        if u[h,0]:
            cap=max(0.,min(pa[h]-st[k,TM],room))
            for z in range(1,W-1):
                d=cap*z/(W-2)
                pv[h,z]=pa[h]-d;dv[h,z]=d;u[h,z]=True
            if allow_off and room>=pa[h]-EPS:
                pv[h,W-1]=0.;dv[h,W-1]=pa[h]
        for z in range(W):
            p=pv[h,z];d=dv[h,z];on=u[h,z]
            if p<0.:continue
            local=-d*dt*(st[k,TF]-st[j,NK])
            for i in range(1 if h==0 else W):
                prev=st[k,TP] if h==0 else pv[h-1,i]
                if prev<0.:continue
                was=(st[k,TU]>.5) if h==0 else u[h-1,i]
                if on and was and abs(p-prev)>st[k,TR]+EPS:continue
                if on and not was and p>st[k,TS]+EPS:continue
                if not on and was and prev>st[k,TD]+EPS:continue
                if h>0 and abs(na[h]+d-na[h-1]-dv[h-1,i])>nr+EPS:continue
                value=local+(st[k,TK] if on and not was else 0.)+(0. if h==0 else val[h-1,i])
                if value<val[h,z]-1.e-9:
                    val[h,z]=value;before[h,z]=i
    z=np.argmin(val[-1])
    if not np.isfinite(val[-1,z]):return np.zeros(H),u0.copy()
    d=np.zeros(H);mask=u0.copy()
    for h in range(H-1,-1,-1):
        d[h]=dv[h,z];mask[h]=u[h,z]
        z=before[h,z]
    return d,mask

@njit(cache=True)
def priorities(x,f,st,rr,ix):
    ans=[]
    for k in range(len(st)):
        if not np.any(x[U,k]>.5):continue
        for ri in ix[k]:
            if ri<0:break
            path=rr[ri];j=int(path[0,0])
            gain=st[k,TF]-st[j,NK]
            if st[j,NC]<=EPS or gain<=EPS:continue
            rough=0.
            for h in range(x.shape[2]):
                if x[U,k,h]<.5:continue
                room=max(0.,min(st[j,NC]-x[N,j,h],room_path(f,path,h)))
                rough+=gain*min(room,x[T,k,h])
            if rough>EPS:ans.append((-rough,k,ri))
    return ans


@njit(cache=True)
def switch2(x,f,st,path,k,j,dt,programmed):
    """Two-state recurrence: state zero keeps baseline, state one is off."""
    H=x.shape[2];pa=x[T,k];na=x[N,j];u0=x[U,k]
    value=np.full((H,2),1.e30)
    before=np.zeros((H,2),np.int64)
    ramp=.5*st[j,NC]
    for h in range(H):
        for z in range(2):
            if z and (u0[h]<.5 or pa[h]>min(st[j,NC]-na[h],room_path(f,path,h))+EPS):continue
            u=(not z) and u0[h]>.5
            pv=pa[h] if not z else 0.
            delta=pa[h]-pv
            local=-delta*dt*(st[k,TF]-st[j,NK])
            score=np.full(2,1.e30)
            for i in range(1 if h==0 else 2):
                v0=st[k,TP] if h==0 else (pa[h-1] if not i else 0.)
                was=(st[k,TU]>.5) if h==0 else (not i and u0[h-1]>.5)
                if u and was and abs(pv-v0)>st[k,TR]+EPS:continue
                if u and not was and pv>st[k,TS]+EPS:continue
                if not u and was and v0>st[k,TD]+EPS:continue
                if h and abs(na[h]+delta-na[h-1]-(pa[h-1]-v0))>ramp+EPS:continue
                if h and value[h-1,i]>=1.e29:continue
                score[i]=(0. if h==0 else value[h-1,i])+local+(st[k,TK] if u and not was else 0.)
            # Fixed first affine row [1,-1], ReLU, then [1,-1] with
            # identity skip. Infinities are handled by the explicit feasibility mask.
            q=int(score[1] < score[0]-1.e-9)
            before[h,z]=q
            if programmed and score[0]<1.e29 and score[1]<1.e29 and q:
                value[h,z]=score[0]-max(0.,score[0]-score[1])
            else:
                value[h,z]=score[q]
    z=int(value[-1,1]<value[-1,0])
    if value[-1,z]>=1.e29:return np.zeros(H),u0.copy()
    delta=np.zeros(H);mask=u0.copy()
    for h in range(H-1,-1,-1):
        if z:
            delta[h]=pa[h];mask[h]=0.
        z=before[h,z]
    return delta,mask


def run(c,p,arm,paths,budget):
    x=p[2].copy();f=p[4].copy()
    rr,ix=paths
    candidates=sorted(priorities(x,f,c.st,rr,ix))[:budget]
    gain=0.;shift=0.;accepted=0;off=0
    for _,k,ri in candidates:
        path=rr[ri];j=int(path[0,0])
        cap,mask=unit_swap(x,f,c.st,path,k,j,c.costs[0],True) if arm=="full" else switch2(x,f,c.st,path,k,j,c.costs[0],arm=="programmed")
        start=(mask>.5)&~np.r_[c.st[k,TU]>.5,mask[:-1]>.5]
        change=cap.sum()*c.costs[0]
        d=change*(c.st[k,TF]-c.st[j,NK])+c.st[k,TK]*(x[V,k].sum()-start.sum())
        if d<=EPS or change<=EPS:continue
        off+=int(np.sum((x[U,k]>.5)&(mask<.5)))
        x[T,k]-=cap;x[N,j]+=cap;x[U,k]=mask;x[V,k]=start
        for h in np.flatnonzero(cap>0.):send_path(f,path,int(h),cap[h])
        shift+=change;gain+=d;accepted+=1
    return (p[0]-gain,p[1],x,p[3],f,p[5]),dict(checks=len(candidates),accepted=accepted,mwh=shift,off=off)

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
    arms=("base","full","arithmetic","programmed")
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
                    zz,info=(p,dict(checks=0,accepted=0,mwh=0.,off=0)) if arm=="base" else run(c,p,arm,paths,protocol["budget"])
                    assert np.array_equal(zz[2][SL],p[2][SL])
                    m=a.verify(data,c,zz)
                    ts[arm].append(perf_counter()-t)
                    row[arm]=dict(m,**info)
            for k,tm in ts.items():row[k]["seconds"]=median(tm[1:])
            assert all(row[k]["eur"]<=row["base"]["eur"]+1.e-5 for k in arms[1:])
            assert all(row[k]["direct_co2_t"]<=row["base"]["direct_co2_t"]+1.e-5 for k in arms[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["base"]["eur"]),row[k]["accepted"],row[k]["off"]) for k in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("programmed","arithmetic"),("arithmetic","full"),("full","base"),("programmed","base")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","mwh","checks","accepted","off"):
            v=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
