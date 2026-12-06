"""Reserve otherwise curtailed energy in the initial battery trajectory."""
from .benchmark_native_clean_first_dispatch import *
from .benchmark_native_decoder import *
from .benchmark_native_commit_route import room_path
from numba import njit

@njit(cache=True)
def reserve_pair(cst,cost,x,f,rr,ix,root,market,mode):
    n,H0=x[T].shape
    signal=np.full((n,H0),np.nan)
    moved=0.
    dt,ec,ed=cost[0],cost[7],cost[8]
    for k in range(n):
        rating=cst[k,BP];energy=cst[k,BE]
        rrho=cst[k,BR]
        if min(rating,energy,rrho)<1.e-6:continue
        bd=limits(cst[k],H0,dt,BP,BE,BR,BL,BH,ec,ed)
        old=x[C,k]-x[B,k]
        excess=np.maximum(0.,x[O,k]+x[WW,k]+x[SW,k])
        if mode==1:
            for ri in ix[k]:
                if ri<0:break
                path=rr[ri];j=int(path[0,0])
                for h in range(H0):
                    avail=x[O,j,h]+x[WW,j,h]+x[SW,j,h]
                    excess[h]=max(excess[h],min(max(0.,avail),max(0.,room_path(f,path,h))))
        best=0.;ii=-1;jj=-1;mw=0.
        for t in range(H0):
            if x[C,k,t]>1.e-6:continue
            if k==root:
                margin=max(0.,cost[12]-(market[1,t]-market[0,t]))
                price=-cost[2]
            else:
                margin=0.;price=0.
            if x[SL,k,t]>1.e-6:
                margin=x[SL,k,t];price=cost[3]
            elif x[T,k,t]>cst[k,TM]+1.e-6 and cst[k,TF]>price:
                margin=x[T,k,t]-cst[k,TM];price=cst[k,TF]
            if mode==1:
                for ri in ix[k]:
                    if ri<0:break
                    line=rr[ri];j=int(line[0,0])
                    room=1.e12
                    for i in range(1,len(line)):
                        l,sg,cp=line[i]
                        if l<0:break
                        room=min(room,cp+sg*f[int(l),t])
                    recv=max(0.,x[SL,j,t])
                    px=cost[3] if recv>1.e-6 else cst[j,TF]
                    if recv<1.e-6:recv=max(0.,x[T,j,t]-cst[j,TM])
                    if j==root and px<-cost[2]:
                        recv=max(recv,cost[12]-(market[1,t]-market[0,t]));px=-cost[2]
                    volume=min(max(0.,room),recv)
                    if volume*px>margin*price+1.e-6:
                        margin=volume;price=px
            for b in range(t):
                if x[B,k,b]>1.e-6:continue
                eff=ec*ed*rrho**(t-b)
                if eff<1.e-6:continue
                volume=min(rating-x[C,k,b],excess[b],min(rating-x[B,k,t],margin)/eff)
                for h in range(b,t):
                    volume=min(volume,(bd[h,1]-x[Q,k,h])/(dt*ec*rrho**(h-b)))
                    if volume<=1.e-6:break
                if volume<=1.e-6:continue
                val=dt*volume*(eff*(price-cst[k,BC])-cst[k,BC])
                if val>best+1.e-6:best=val;ii=b;jj=t;mw=volume
        if ii>=0:
            signal[k]=old/rating
            signal[k,ii]+=mw/rating
            signal[k,jj]-=mw*ec*ed*rrho**(jj-ii)/rating
            moved+=mw*dt
    return signal,moved

@contextmanager
def install_storage(mode):
    raw=m.a.d.base
    stats=[0.,0.]
    if mode!="base":
        def inject(net,r):
            data,c,q,y,tr=raw(net,r)
            paths=m.prepare(c,14)
            root=int(c.topology[-1,0])
            s,v=reserve_pair(c.st,c.costs,q[2],q[4],*paths,root,q[5],int(mode=="routed"))
            stats[0]=v
            if v>1.e-7:
                z=y.copy()
                active=np.isfinite(s)
                z[:,:,2]=np.where(active,s,z[:,:,2])
                vq=m.a.d.dispatch(c,z)
                touched=np.any(active,axis=1)
                end_bad=np.abs(vq[2][Q,:,-1]-q[2][Q,:,-1])>1.e-6
                realized=(vq[2][C]-vq[2][B])/np.maximum(c.st[:,BP,None],1.e-9)
                power_bad=np.any(active & (np.abs(realized-np.where(active,s,0.))>1.e-6),axis=1)
                rejected=touched&(end_bad|power_bad)
                if np.any(rejected):
                    z[rejected,:,2]=y[rejected,:,2]
                    vq=m.a.d.dispatch(c,z)
                touched &= ~rejected
                assert np.allclose(vq[2][Q,touched,-1],q[2][Q,touched,-1],rtol=0.,atol=1.e-6)
                stats[0]=float(np.maximum(0.,vq[2][C]-q[2][C]).sum()*c.costs[0])
                q=vq;y=z
                stats[1]=int(touched.sum())
            return data,c,q,y,tr
        m.a.d.base=inject
    try:yield stats
    finally:m.a.d.base=raw

def go_storage(net,recipes,rank,ck,r,arm):
    data,c,p,q,acts,info=e.replay(net,recipes,rank,ck,r,[])
    mv=m.a.verify(data,c,q)
    if arm=="base":return dict(mv,moved=0.,batteries=0,accepted=0,raw_delta=0.)
    with install_storage(arm) as edits:
        b,cc,p2,z,_,_=e.replay(net,recipes,rank,ck,r,[])
    assert tuple(data.zones)==tuple(b.zones)
    got=m.a.verify(b,cc,z)
    accept=(got["eur"]<mv["eur"]-1.e-6 and got["direct_co2_t"]<=mv["direct_co2_t"]+1.e-6
            and np.all(z[2][m.SL]<=q[2][m.SL]+1.e-7))
    return dict(got if accept else mv,moved=edits[0],batteries=edits[1],
                accepted=int(accept),raw_delta=got["eur"]-mv["eur"],raw_ens=got["ens"]-mv["ens"],
                raw_co2=got["direct_co2_t"]-mv["direct_co2_t"])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","cohort","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    m.clean_offers=e.d.offers_sparse
    cases=json.loads(opt.cohort.read_bytes())["test"]
    conf=opt.out/"protocol.json"
    frozen=json.dumps(dict(ids=[it["scenario_id"] for it in cases],
                           code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if conf.exists():assert conf.read_text()==frozen
    else:conf.write_text(frozen)
    rows=[];arms=("base","local","routed")
    for i,it in enumerate(cases):
        dst=opt.out/(it["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};times={arm:[] for arm in arms}
            r=dict(file=it["path"],uuid=it["scenario_id"])
            for repeat in range(3):
                j=(i+repeat)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter();row[arm]=go_storage(net,recipes,rank,ck,r,arm)
                    times[arm].append(perf_counter()-t)
            for k,tm in times.items():row[k]["seconds"]=median(tm[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["base"]["eur"]),row[k]["moved"]) for k in arms[1:]],flush=True)
    ans=dict(n=len(rows))
    for arm,base in (("local","base"),("routed","base"),("routed","local")):
        sub=ans[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","moved","batteries","accepted","raw_delta","gross_exports","gross_imports"):
            v=np.asarray([r[arm][k]-r[base][k] for r in rows])
            sub[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-8).sum()),higher=int((v>1.e-8).sum()))
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()