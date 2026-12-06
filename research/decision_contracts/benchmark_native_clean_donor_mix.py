"""Matched clean source mix for full fossil outages, after the frozen learned hybrid."""
from .benchmark_native_nuclear_donor_pool import *
from .benchmark_native_decoder import O,WI,WW,SO,SW

@njit(cache=True)
def source_caps(x,st,pa):
    n,H=x[T].shape
    cap=np.empty((4,n,H))
    price=np.empty((4,n))
    for k in range(n):
        price[:,k]=np.array([-pa[6],-pa[4],-pa[4],st[k,NK]])
        for h in range(H):
            cap[:,k,h]=np.array([x[O,k,h],x[WW,k,h],x[SW,k,h],nuclear_headroom(x,st,k,h)])
    return cap,price

@njit(cache=True)
def clean_rank(x,f,st,pa,rr,ix):
    cap,price=source_caps(x,st,pa)
    ans=[]
    for k in range(len(st)):
        if not np.any(x[U,k]>.5):continue
        for ri in ix[k]:
            if ri<0:break
            path=rr[ri];j=int(path[0,0]);rough=0.
            for h in range(x.shape[2]):
                if x[U,k,h]<.5:continue
                room=max(0.,min(x[T,k,h],room_path(f,path,h)))
                for a in range(4):
                    gain=st[k,TF]-price[a,j]
                    if gain<=EPS:continue
                    vol=min(room,max(0.,cap[a,j,h]));rough+=gain*vol
                    room-=vol
                    if room<=EPS:break
            if rough>EPS:ans.append((-rough,k,ri))
    return ans

@njit(cache=True)
def clean_offers(x,f,st,pa,r,target,mode):
    cap,price=source_caps(x,st,pa)
    H=x.shape[2];work=f.copy()
    take=np.zeros((len(r),4,H));g=np.zeros(H)
    # Alternatives at the same node are distinct energy sources, not distinct paths.
    for h in range(H):
        left=x[T,target,h]
        for a in range(4):
            if (mode==1 and a!=3) or (mode==2 and a==3):continue
            for i,path in enumerate(r):
                src=int(path[0,0])
                gain=st[target,TF]-price[a,src]
                if gain<=EPS:continue
                v=min(left,cap[a,src,h],max(0.,room_path(work,path,h)))
                if v<=EPS:continue
                take[i,a,h]=v;g[h]+=gain*v
                send_path(work,path,h,v);left-=v
                if left<=EPS:break
            if left<=EPS:break
    return take,g

def mixed(c,p,arm,paths,budget):
    if arm=="base":return p,dict(checks=0,accepted=0,off=0,mwh=0.,pool_only_hours=0)
    x=p[2].copy();f=p[4].copy()
    rr,ix=paths;candidates={}
    for _,k,ri in sorted(clean_rank(x,f,c.st,c.costs,rr,ix)):
        if k not in candidates:candidates[k]=[]
        src=int(rr[ri,0,0])
        if all(int(rr[i,0,0])!=src for i in candidates[k]):
            candidates[k].append(ri)
    checks=accepted=off=complement=0;gain=shift=0.
    mode={"nuclear":1,"surplus":2,"mixed":3}[arm]
    for k,i in list(candidates.items())[:budget]:
        r=rr[np.asarray(i[:4])]
        src=r[:,0,0].astype(int)
        offers,g=clean_offers(x,f,c.st,c.costs,r,k,mode)
        cap=offers.sum((0,1))
        avg=np.divide(g,cap,out=np.zeros_like(cap),where=cap>EPS)
        before=x[U,k]>.5
        both=(offers[:,:3].sum((0,1))>EPS)&(offers[:,3].sum(0)>EPS)
        complement+=int(np.sum(before&(cap>=x[T,k]-EPS)&both))
        d,status=choose(x,c.st,k,cap,avg,c.costs[0]);checks+=1
        starts=(status>.5)&~np.r_[c.st[k,TU]>.5,status[:-1]>.5]
        savings=c.costs[0]*float(avg@d)+c.st[k,TK]*(x[V,k].sum()-starts.sum())
        if savings<=EPS or d.sum()<=EPS:continue
        fraction=np.divide(d,cap,out=np.zeros_like(cap),where=cap>EPS)
        actual=offers*fraction
        assert np.allclose(actual.sum((0,1)),d,atol=EPS)
        x[T,k]-=d;x[U,k]=status;x[V,k]=starts
        for path,j,part in zip(r,src,actual):
            x[O,j]-=part[0]
            x[WW,j]-=part[1];x[WI,j]+=part[1]
            x[SW,j]-=part[2];x[SO,j]+=part[2]
            x[N,j]+=part[3]
            dj=part.sum(0)
            for h in np.flatnonzero(dj>0.):send_path(f,path,int(h),dj[h])
        gain+=savings;shift+=c.costs[0]*d.sum()
        off+=int(np.sum(before&(status<.5)));accepted+=1
    return (p[0]-gain,p[1],x,p[3],f,p[5]),dict(checks=checks,accepted=accepted,off=off,mwh=shift,pool_only_hours=complement)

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
    arms=("base","single","nuclear","surplus","mixed")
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
                    p,_=run(c,p,"fill",paths,protocol["budget"]); zz,info=pooled(c,p,"one",paths,protocol["budget"]) if arm=="single" else mixed(c,p,arm,paths,protocol["budget"])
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
    for arm,base in (("mixed","single"),("mixed","nuclear"),("mixed","surplus"),("mixed","base"),("nuclear","base"),("surplus","base")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","mwh","checks","accepted","off","pool_only_hours","gross_exports","gross_imports"):
            v=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
