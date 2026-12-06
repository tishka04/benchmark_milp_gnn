"""Pool simultaneous routed nuclear donors for one fossil outage on native trees."""
from .benchmark_native_routed_nuclear_diversify import *
from .benchmark_native_export_nuclear import nuclear_headroom

@njit(cache=True)
def donate(x,f,st,paths,target):
    # All source paths terminate at target. Consume shared signed capacity once.
    H=x.shape[2]
    take=np.zeros((len(paths),H))
    work=f.copy()
    for h in range(H):
        left=x[T,target,h]
        for i,path in enumerate(paths):
            src=int(path[0,0])
            v=min(left,nuclear_headroom(x,st,src,h),max(0.,room_path(work,path,h)))
            if v<=EPS:continue
            take[i,h]=v
            send_path(work,path,h,v)
            left-=v
            if left<=EPS:break
    return take

@njit(cache=True)
def choose(x,st,tar,capacity,benefit,dt):
    # Scale the certified per-hour pool; each donor's ramp box is independently safe.
    H=x.shape[2];W=13
    base=x[T,tar];u0=x[U,tar]
    pv=np.full((H,W),-1.);use=np.zeros((H,W));on=np.zeros((H,W),np.bool_)
    val=np.full((H,W),np.inf);prev=np.full((H,W),-1)
    for h in range(H):
        pv[h,0]=base[h];on[h,0]=u0[h]>.5
        if on[h,0] and capacity[h]>EPS:
            cap=max(0.,min(capacity[h],base[h]-st[tar,TM]))
            if cap>EPS:
                for i in range(1,W-1):
                    use[h,i]=cap*i/(W-2)
                    pv[h,i]=base[h]-use[h,i];on[h,i]=True
            if capacity[h]>=base[h]-EPS:
                pv[h,W-1]=0.;use[h,W-1]=base[h]
        for i in range(W):
            p=pv[h,i];v=on[h,i]
            if p<0.:continue
            local=-benefit[h]*use[h,i]*dt
            for j in range(1 if h==0 else W):
                q=st[tar,TP] if h==0 else pv[h-1,j]
                u=st[tar,TU]>.5 if h==0 else on[h-1,j]
                if q<0.:continue
                if u and v and abs(p-q)>st[tar,TR]+EPS:continue
                if not u and v and p>st[tar,TS]+EPS:continue
                if u and not v and q>st[tar,TD]+EPS:continue
                z=local+(st[tar,TK] if v and not u else 0.)+(0. if h==0 else val[h-1,j])
                if z<val[h,i]-1.e-9:val[h,i]=z;prev[h,i]=j
    k=np.argmin(val[-1]);d=np.zeros(H);status=u0.copy()
    if not np.isfinite(val[-1,k]):return d,status
    for h in range(H-1,-1,-1):
        d[h]=use[h,k];status[h]=on[h,k];k=prev[h,k]
    return d,status

def pooled(c,p,arm,paths,budget):
    if arm=="base":return p,dict(checks=0,accepted=0,off=0,mwh=0.,pool_only_hours=0)
    x=p[2].copy();f=p[4].copy()
    rr,ix=paths
    candidates={}
    for _,k,ri in sorted(priorities(x,f,c.st,rr,ix)):
        if k not in candidates:candidates[k]=[]
        src=int(rr[ri,0,0])
        if all(int(rr[i,0,0])!=src for i in candidates[k]):
            candidates[k].append(ri)
    checks=accepted=off=pool_only_hours=0;gain=shift=0.
    for k,i in list(candidates.items())[:budget]:
        r=rr[np.asarray(i[:(1 if arm=="one" else 4)])]
        src=r[:,0,0].astype(int)
        offers=donate(x,f,c.st,r,k)
        cap=offers.sum(0)
        weights=c.st[k,TF]-c.st[src,NK]
        avg=np.divide(weights@offers,cap,out=np.zeros_like(cap),where=cap>EPS)
        before=x[U,k]>.5
        pool_only_hours+=int(np.sum(before&(cap>=x[T,k]-EPS)&(offers.max(0)<x[T,k]-EPS)))
        d,status=choose(x,c.st,k,cap,avg,c.costs[0]);checks+=1
        starts=(status>.5)&~np.r_[c.st[k,TU]>.5,status[:-1]>.5]
        savings=c.costs[0]*float(avg@d)+c.st[k,TK]*(x[V,k].sum()-starts.sum())
        if savings<=EPS or d.sum()<=EPS:continue
        fraction=np.divide(d,cap,out=np.zeros_like(cap),where=cap>EPS)
        actual=offers*fraction
        assert np.allclose(actual.sum(0),d,atol=EPS)
        x[T,k]-=d;x[U,k]=status;x[V,k]=starts
        for path,j,dj in zip(r,src,actual):
            x[N,j]+=dj
            for h in np.flatnonzero(dj>0.):send_path(f,path,int(h),dj[h])
        gain+=savings;shift+=c.costs[0]*d.sum()
        off+=int(np.sum(before&(status<.5)));accepted+=1
    return (p[0]-gain,p[1],x,p[3],f,p[5]),dict(checks=checks,accepted=accepted,off=off,mwh=shift,pool_only_hours=pool_only_hours)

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
    arms=("base","one","pool")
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
                    p,_=run(c,p,"fill",paths,protocol["budget"]); zz,info=pooled(c,p,arm,paths,protocol["budget"])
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
    for arm,base in (("pool","one"),("pool","base"),("one","base")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","mwh","checks","accepted","off","pool_only_hours","gross_exports","gross_imports"):
            v=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
