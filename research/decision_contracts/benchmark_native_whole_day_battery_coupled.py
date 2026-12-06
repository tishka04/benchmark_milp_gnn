"""Joint full-day fossil and battery corrections with terminal stock unchanged."""
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch

from .benchmark_native_whole_day_clean_commitment import a,build,CAP,EPS,T,U,V,SL,Q,PQ,DB,TC,TM,TR,TS,TD,TF,TK,TP,TU
from .benchmark_native_decoder import O,WW,SW,WI,SO,C,B,BM,BP,BE,BI,BC,BR
from .benchmark_native_whole_day_clean_commitment import correction as whole_day, renewable_cover,prepare

@njit(cache=True)
def move(old,soc,ch,ds,on,spare,s,par,coupled):
    # All flows stay fixed. Keeping the same signed exchange is exact when
    # reduced thermal plus any incremental charge is covered by local spare.
    H=len(old);P=10;S=11 if coupled else 1
    dt,ec,ed=par[0],par[7],par[8]
    pp=np.full((H,P),-1.)
    bb=np.zeros((H,S))
    val=np.full((H,P,S),np.inf)
    before=np.full((H,P,S,2),-1)
    for h in range(H):
        pp[h,0]=old[h]
        if on[h]>.5:
            pp[h,1]=0.
            for j in range(2,P):
                pp[h,j]=s[TM]+(old[h]-s[TM])*(j-2)/(P-3)
        bb[h,0]=soc[h]
        for j in range(1,S):
            bb[h,j]=soc[h] if h==H-1 else s[BE]*(j-1)/(S-2)
        for k in range(P):
            pt=pp[h,k]
            if pt<0.:continue
            u=(on[h]>.5) if k==0 else pt>EPS
            for z in range(S):
                for i in range(1 if h==0 else P):
                    p0=s[TP] if h==0 else pp[h-1,i]
                    if p0<0.:continue
                    p_on=(s[TU]>.5) if h==0 else (on[h-1]>.5 if i==0 else p0>EPS)
                    if u and p_on and abs(pt-p0)>s[TR]+EPS:continue
                    if u and not p_on and pt>s[TS]+EPS:continue
                    if not u and p_on and p0>s[TD]+EPS:continue
                    for y in range(1 if h==0 else S):
                        before_soc=s[BI] if h==0 else bb[h-1,y]
                        prior=0. if h==0 else val[h-1,i,y]
                        if not np.isfinite(prior):continue
                        if z==0 and y==0:
                            charge,dis=ch[h],ds[h]
                        else:
                            jump=bb[h,z]-s[BR]*before_soc
                            charge=max(0.,jump)/(dt*ec)
                            dis=max(0.,-jump)*ed/dt
                        if max(charge,dis)>s[BP]+EPS:continue
                        clean=old[h]-pt+charge-dis-ch[h]+ds[h]
                        if clean< -EPS or clean>spare[0,h]+spare[1,h]+spare[2,h]+EPS:continue
                        o=min(max(0.,clean),spare[0,h])
                        w=max(0.,clean-o)
                        cost=prior+dt*(s[TF]*pt+s[BC]*(charge+dis)-par[6]*o-par[4]*w)
                        if u and not p_on:cost+=s[TK]
                        if cost<val[h,k,z]-1.e-9:
                            val[h,k,z]=cost
                            before[h,k,z,0]=i
                            before[h,k,z,1]=y
    # z=0 means exactly incumbent terminal energy.
    k=np.argmin(val[-1,:,0]);z=0
    p=old.copy();q=soc.copy();u=on.copy()
    bc=ch.copy();bd=ds.copy()
    if not np.isfinite(val[-1,k,z]):
        return p,q,u,bc,bd
    for h in range(H-1,-1,-1):
        p[h]=pp[h,k];q[h]=bb[h,z]
        if k!=0:u[h]=p[h]>EPS
        i,y=before[h,k,z,0],before[h,k,z,1]
        if z!=0 or y!=0:
            previous=s[BI] if h==0 else bb[h-1,y]
            jump=q[h]-s[BR]*previous
            bc[h]=max(0.,jump)/(dt*ec)
            bd[h]=max(0.,-jump)*ed/dt
        k,z=i,y
    return p,q,u,bc,bd

def correction(c,p,arm,budget):
    orig=p[2]
    x=orig.copy()
    cost=p[0]
    spare=x[[O,WW,SW]]
    cap=np.sum(spare,axis=0)
    # Match the unit menu for coupled and fixed battery, even when only the
    # coupled arm can shift clean electricity into deficient hours.
    score=np.sum(np.minimum(x[T],cap+c.st[:,BP,None]),axis=1)*c.st[:,TF]
    score*=((c.st[:,BE]>EPS)&(c.st[:,BP]>EPS)&(cap.sum(1)>EPS))
    units=[int(k) for k in np.argsort(-score,kind="stable") if score[k]>EPS][:budget]
    off=0;stocks=0;edits=0
    for k in units:
        s=c.st[k]
        pt,q,u,newc,newb=move(x[T,k],x[Q,k],x[C,k],x[B,k],x[U,k],spare[:,k],s,c.costs,arm=="coupled")
        needs=x[T,k]-pt+newc-newb-x[C,k]+x[B,k]
        avail=cap[k]
        assert np.min(needs)>=-EPS and np.max(needs-avail)<=EPS
        waste=np.minimum(np.maximum(0.,needs),x[O,k])
        wind=np.minimum(np.maximum(0.,needs-waste),x[WW,k])
        sun=np.minimum(np.maximum(0.,needs-waste-wind),x[SW,k])
        starts=(u>.5)&~np.r_[s[TU]>.5,u[:-1]>.5]
        savings=c.costs[0]*(s[TF]*(x[T,k]-pt).sum()+s[BC]*(x[C,k]+x[B,k]-newc-newb).sum()+
                            c.costs[6]*waste.sum()+c.costs[4]*(wind+sun).sum())+s[TK]*(x[V,k].sum()-starts.sum())
        if savings<=EPS:continue
        off+=int(np.sum((x[U,k]>.5)&(u<.5)))
        stocks+=int(np.any(np.abs(q-x[Q,k])>EPS))
        x[T,k]=pt;x[U,k]=u;x[V,k]=starts
        x[Q,k]=q;x[C,k]=newc;x[B,k]=newb;x[BM,k]=newc>EPS
        x[O,k]-=waste;x[WW,k]-=wind;x[WI,k]+=wind;x[SW,k]-=sun;x[SO,k]+=sun
        cost-=savings;edits+=1
    return (cost,p[1],x,p[3],p[4],p[5]),dict(probed=len(units),off=off,stocks=stocks,edits=edits)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--budget",type=int,default=16)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    ck=torch.load(opt.checkpoint,weights_only=True)
    torch.set_num_threads(1)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=a.d.get_models()
    cohort=json.loads(opt.cohort.read_bytes())["test"]
    assert len({r["scenario_id"] for r in cohort})==24
    protocol=dict(ids=[r["scenario_id"] for r in cohort],budget=opt.budget,
                  source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    fn=opt.out/"protocol.json"
    if fn.exists():assert json.loads(fn.read_bytes())==protocol
    else:fn.write_text(json.dumps(protocol))
    rows=[]
    for i,r in enumerate(cohort):
        uid=r["scenario_id"]
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};ts={k:[] for k in ("base","fixed","coupled")}
            for j in range(3):
                arms=("base","fixed","coupled")
                idx=(i+j)%3
                for arm in arms[idx:]+arms[:idx]:
                    t=perf_counter()
                    data,c,p,bm,*_=build(net,recipes,rank,ck,dict(file=r["path"],uuid=uid),[],CAP)
                    supply=renewable_cover(p[2],p[4],c.topology)
                    merit=(np.minimum(p[2][T],supply)*(c.st[:,TF,None]+max(0.,c.costs[4]))).sum(1)
                    units=[int(k) for k in np.argsort(-merit,kind="stable") if merit[k]>EPS][:16]
                    p,_=whole_day(c,p,prepare(c,14),units,True)
                    q,info=(p,dict(probed=0,off=0,stocks=0,edits=0)) if arm=="base" else correction(c,p,arm,opt.budget)
                    assert np.array_equal(q[2][Q,:,-1],p[2][Q,:,-1])
                    assert all(np.array_equal(p[2][k],q[2][k]) for k in (SL,PQ,DB))
                    aud=a.verify(data,c,q)
                    assert aud["eur"]<=p[0]+1.e-5 and aud["direct_co2_t"]<=bm["direct_co2_t"]+1.e-5
                    ts[arm].append(perf_counter()-t)
                    row[arm]=dict(aud,**info)
            for k,tt in ts.items():row[k]["seconds"]=median(tt[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["base"]["eur"]),row[k]["stocks"]) for k in ("fixed","coupled")],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("coupled","fixed"),("coupled","base"),("fixed","base")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","probed","off","stocks"):
            vals=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(vals)),p90=float(np.quantile(vals,.9)),total=float(vals.sum()),
                      lower=int(sum(vals< -1.e-6)),higher=int(sum(vals>1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
