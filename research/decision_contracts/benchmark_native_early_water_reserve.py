"""Chronological, physically capped water reservation in the initial decoder."""
from .benchmark_native_clean_first_dispatch import *
from .benchmark_native_decoder import *
from numba import njit
from .benchmark_native_commit_route import room_path

@njit
def decode_pinned(x,st,topo,blocks,params,dr_cost,prior,y,water):
    nz,nt=x.shape[:2]
    out=np.zeros((25,nz,nt))
    blocks_out=np.zeros_like(blocks)
    flow=np.zeros((nz-1,nt)); market=np.zeros((3,nt))
    dt, imp, exp, voll, ressp, hysp, ovsp, bec, bed, pec, ped, drm, marketcap=params
    bbound=np.empty((nz,nt,2)); pbound=np.empty_like(bbound)
    dfut=np.zeros((nz,nt))
    for j in range(nz):
        bbound[j]=limits(st[j],nt,dt,BP,BE,BR,BL,BH,bec,bed)
        pbound[j]=limits(st[j],nt,dt,PP,PE,PR,PL,PH,pec,ped)
        for k in range(nt-2,-1,-1):
            dfut[j,k]=dfut[j,k+1]+x[j,k+1,L]*drm
    events=np.zeros(nz)
    obj=0.; ue=0.
    for k in range(nt):
        other=np.zeros(nz)
        for i in range(nz):
            j,parent,line=int(topo[i,0]),int(topo[i,1]),int(topo[i,2])
            sign,cap=topo[i,3:]
            a=st[j]; w=x[j,k]; v=y[j,k]
            prevp=a[TP] if k==0 else out[T,j,k-1]
            prevu=a[TU] if k==0 else out[U,j,k-1]
            pt,ut=0.,0.
            if a[TC]>1e-6 and (prior[j,k]+v[0]>0 or (prevu>0 and prevp>a[TD]+1e-8)):
                lt=max(a[TM],prevp-a[TR]) if prevu>0 else a[TM]
                ht=min(a[TC],prevp+a[TR]) if prevu>0 else a[TS]
                pt=min(ht,max(lt,a[TC]*(.70+v[1]))); ut=1.
            out[T,j,k],out[U,j,k],out[V,j,k]=pt,ut,max(0.,ut-prevu)
            b0=a[BI] if k==0 else out[Q,j,k-1]
            cb,db,bs=storage(a,BP,BE,BR,bec,bed,b0,dt,v[2]*a[BP],bbound[j,k,0],bbound[j,k,1])
            out[C,j,k],out[B,j,k],out[Q,j,k],out[BM,j,k]=cb,db,bs,int(cb>0.)
            p0=a[PI] if k==0 else out[PQ,j,k-1]
            cp,dp,ps=storage(a,PP,PE,PR,pec,ped,p0,dt,v[3]*a[PP],pbound[j,k,0],pbound[j,k,1])
            out[P,j,k],out[PD,j,k],out[PQ,j,k],out[PM,j,k]=cp,dp,ps,int(cp>0.)
            # Keep each DR deferral below its ramp so it can turn off next period.
            backlog=0. if k==0 else out[DB,j,k-1]/dt
            drcap=min(w[L],a[DR],max(0.,dfut[j,k]-backlog),blocks[j,k].sum())
            shed=0.; rec=0.; dr_eur=0.
            if v[6]>0. and drcap>=.1 and events[j]<a[DM]:
                shed=max(.1,min(v[6]*w[L],drcap)); events[j]+=1
                remain=shed
                for b in range(len(dr_cost)):
                    q=min(remain,blocks[j,k,b]); blocks_out[j,k,b]=q
                    remain-=q; dr_eur+=q*dr_cost[b]
            else:
                rec=min(backlog,w[L]*drm,max(0.,backlog-dfut[j,k],-v[6]*w[L]*drm))
            out[DS,j,k],out[DX,j,k],out[DB,j,k],out[DA,j,k]=shed,rec,max(0.,dt*(backlog+shed-rec)),int(shed>0.)
            base=pt+w[R]+db-cb+dp-cp+shed-rec-w[D]+other[j]
            sol,wind=w[S],w[W]
            stock=(a[HI] if k==0 else out[HQ,j,k-1])+dt*w[I]
            rel=min(a[HC],stock/dt,max(0.,cap-base-sol-wind)+v[5]*a[HC])
            if water[j,k]>=0.:rel=min(a[HC],stock/dt,water[j,k])
            rel=max(0.,rel); hspill=max(0.,(stock-dt*rel-a[HE])/dt) if a[HE]>1e-6 else 0.
            out[H,j,k],out[HS,j,k],out[HQ,j,k]=rel,hspill,max(0.,stock-dt*(rel+hspill)) if a[HE]>1e-6 else 0.
            nl,nh=a[NM],a[NC]
            if k>0:
                nl=max(nl,out[N,j,k-1]-.5*a[NC]); nh=min(nh,out[N,j,k-1]+.5*a[NC])
            pn=min(nh,max(nl,min(a[NC],max(a[NM],cap-base-sol-wind-rel))+v[4]*a[NC]))
            out[N,j,k]=pn
            actual=base+rel+pn+sol+wind
            sent=max(-cap,min(cap,actual)); outside=actual-sent
            if line>=0:
                flow[line,k]=sign*sent
                other[parent]+=sent
            else:
                market[0,k]=max(0.,-sent); market[1,k]=max(0.,sent)
                market[2,k]=int(sent<0. and marketcap>1.e-6)
                obj+=market[0,k]*imp+market[1,k]*exp
            spill=min(max(0.,outside),sol+wind)
            frac=spill/max(1e-12,sol+wind)
            out[SO,j,k],out[SW,j,k],out[WI,j,k],out[WW,j,k]=sol*(1.-frac),sol*frac,wind*(1.-frac),wind*frac
            sl=max(0.,-outside); ov=max(0.,outside-sol-wind)
            out[SL,j,k],out[O,j,k]=sl,ov
            ue+=sl*dt
            obj+=a[TF]*pt+a[TK]*out[V,j,k]+a[NK]*pn+ressp*spill+hysp*hspill+ovsp*ov
            obj+=a[BC]*(cb+db)+a[PC]*(cp+dp)+dr_eur+voll*sl
    return obj,ue,out,blocks_out,flow,market


@njit(cache=True)
def reserve(cst,cost,x,f,rr,ix,root,market,mode):
    n,H0=x[H].shape
    release=np.full((n,H0),-1.)
    moved=0.
    dt=cost[0]
    for k in range(n):
        if min(cst[k,HC],cst[k,HE])<=1.e-6:continue
        # Track the exact difference in inventory against the original day.
        level=x[HQ,k].copy()
        h=x[H,k].copy()
        free=np.minimum(h,np.maximum(0.,x[WW,k]+x[SW,k]+x[O,k]))
        bestscore=0.;bestfrom=-1;bestto=-1;maxmove=0.
        for t in range(H0):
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
                    # These paths point to k; invert to send water output to j.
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
                if free[b]<=1.e-6:continue
                transfer=min(free[b],cst[k,HC]-h[t],margin)
                # Releasing less at b can increase spill at an intermediate
                # hour unless every affected hour has enough headroom.
                for j in range(b,t):
                    transfer=min(transfer,(cst[k,HE]-level[j])/dt)
                    if transfer<=1.e-6:break
                if transfer<=1.e-6:continue
                proxy=transfer*dt*price
                if proxy>bestscore+1.e-6:
                    bestscore=proxy;bestfrom=b;bestto=t;maxmove=transfer
        if bestfrom>=0:
            release[k]=h
            release[k,bestfrom]-=maxmove
            release[k,bestto]+=maxmove
            moved+=dt*maxmove
    return release,moved

@contextmanager
def install_water(mode):
    raw=m.a.d.base
    stats=[0.,0.]
    if mode!="base":
        def inject(net,r):
            data,c,q,y,tr=raw(net,r)
            paths=m.prepare(c,14)
            root=int(c.topology[-1,0])
            water,v=reserve(c.st,c.costs,q[2],q[4],*paths,root,q[5],int(mode=="routed"))
            stats[0]=v
            if v>1.e-7:
                z=decode_pinned(c.dyn,c.st,c.topology,c.block,c.costs,c.dr_cost,
                                c.commitment_prior,np.asarray(y,dtype=np.float64),water)
                active=np.any(water>=0.,axis=1)
                assert np.allclose(z[2][H,active],water[active],rtol=0.,atol=1.e-6)
                assert np.allclose(z[2][HQ,active,-1],q[2][HQ,active,-1],rtol=0.,atol=1.e-6)
                q=z
                stats[1]=int(active.sum())
            return data,c,q,y,tr
        m.a.d.base=inject
    try:yield stats
    finally:m.a.d.base=raw

def go_water(net,recipes,rank,ck,r,arm):
    data,c,p,q,acts,info=e.replay(net,recipes,rank,ck,r,[])
    mv=m.a.verify(data,c,q)
    if arm=="base":return dict(mv,moved=0.,reservoirs=0,accepted=0,raw_delta=0.)
    with install_water(arm) as edits:
        b,cc,p2,z,_,_=e.replay(net,recipes,rank,ck,r,[])
    assert tuple(data.zones)==tuple(b.zones)
    got=m.a.verify(b,cc,z)
    accept=(got["eur"]<mv["eur"]-1.e-6 and got["direct_co2_t"]<=mv["direct_co2_t"]+1.e-6
            and np.all(z[2][m.SL]<=q[2][m.SL]+1.e-7))
    return dict(got if accept else mv,moved=edits[0],reservoirs=edits[1],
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
                    t=perf_counter();row[arm]=go_water(net,recipes,rank,ck,r,arm)
                    times[arm].append(perf_counter()-t)
            for k,tm in times.items():row[k]["seconds"]=median(tm[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["base"]["eur"]),row[k]["moved"]) for k in arms[1:]],flush=True)
    ans=dict(n=len(rows))
    for arm,base in (("local","base"),("routed","base"),("routed","local")):
        sub=ans[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","moved","reservoirs","accepted","raw_delta","gross_exports","gross_imports"):
            v=np.asarray([r[arm][k]-r[base][k] for r in rows])
            sub[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-8).sum()),higher=int((v>1.e-8).sum()))
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()