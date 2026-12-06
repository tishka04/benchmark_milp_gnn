"""Refresh a target's score only when accepted dispatch intersects its routes."""
from .benchmark_native_clean_donor_rank_student import *

def footprint(r):
    return {int(a) for a in r[:,0,0]}, {int(a) for a in r[:,1:,0].ravel() if a>=0.}

def refresh(c,p,arm,paths,budget):
    if arm=="old":return spec_scores(c,p,"fixed",paths,budget,None)
    x=p[2].copy();f=p[4].copy()
    cand=student.candidates(c,x,f,paths,32)
    live=list(range(len(cand)))
    scores=np.zeros(len(cand))
    checks=acc=off=touch=0;gain=shift=0.
    footprints=[footprint(r) for _,r in cand]
    def mk_score(z):
        k,r=cand[z]
        offers,g=offers_sparse(x,f,c.st,c.costs,r,k,2)
        cap=offers.sum((0,1))
        avg=np.divide(g,cap,out=np.zeros_like(cap),where=cap>m.EPS)
        return score_fixed(x,c.st,k,cap,avg,c.costs[0])
    for z in live:scores[z]=mk_score(z)
    for _ in range(min(budget,len(live))):
        z=max(live,key=lambda i:(scores[i],-i))
        live.remove(z);k,r=cand[z]
        offers,g=offers_sparse(x,f,c.st,c.costs,r,k,2)
        cap=offers.sum((0,1))
        avg=np.divide(g,cap,out=np.zeros_like(cap),where=cap>m.EPS)
        before=x[m.U,k]>.5
        d,status=m.choose(x,c.st,k,cap,avg,c.costs[0]);checks+=1
        starts=(status>.5)&~np.r_[c.st[k,m.TU]>.5,status[:-1]>.5]
        savings=c.costs[0]*float(avg@d)+c.st[k,m.TK]*(x[m.V,k].sum()-starts.sum())
        if savings<=m.EPS or d.sum()<=m.EPS:continue
        fraction=np.divide(d,cap,out=np.zeros_like(cap),where=cap>m.EPS)
        actual=offers*fraction
        assert np.allclose(actual.sum((0,1)),d,atol=m.EPS)
        x[m.T,k]-=d;x[m.U,k]=status;x[m.V,k]=starts
        changed_sources=set();changed_edges=set()
        for path,part in zip(r,actual):
            if part.sum()<=m.EPS:continue
            j=int(path[0,0]);changed_sources.add(j)
            x[m.O,j]-=part[0]
            x[m.WW,j]-=part[1];x[m.WI,j]+=part[1]
            x[m.SW,j]-=part[2];x[m.SO,j]+=part[2]
            dj=part.sum(0)
            for h in np.flatnonzero(dj>0.):m.send_path(f,path,int(h),dj[h])
            changed_edges.update(int(a) for a in path[1:,0] if a>=0.)
        gain+=savings;shift+=c.costs[0]*d.sum()
        off+=int(np.sum(before&(status<.5)));acc+=1
        if checks<budget:
            for i in live:
                src,line=footprints[i]
                if arm=="refreshall" or not(src.isdisjoint(changed_sources) and line.isdisjoint(changed_edges)):
                    scores[i]=mk_score(i);touch+=1
    return (p[0]-gain,p[1],x,p[3],f,p[5]),dict(checks=checks,accepted=acc,off=off,mwh=shift,eligible=len(cand),rescores=touch)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","cohort","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    cases=json.loads(opt.cohort.read_bytes())["test"]
    conf=opt.out/"protocol.json"
    frozen=json.dumps(dict(ids=[it["scenario_id"] for it in cases],
                           code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if conf.exists():assert conf.read_text()==frozen
    else:conf.write_text(frozen)
    rows=[];m.clean_offers=offers_sparse
    arms=("old","refresh","refreshall")
    for i,it in enumerate(cases):
        dst=opt.out/(it["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};times={arm:[] for arm in arms};stages={arm:[] for arm in times}
            for repeat in range(3):
                j=(i+repeat)%len(arms)
                outputs={}
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter()
                    data,c,p,*_=m.build(net,recipes,rank,ck,dict(file=it["path"],uuid=it["scenario_id"]),[],m.CAP)
                    p=m.finish(c,p);p,_=m.apply_bounded(c,p,[0.,100.,500.,2000.])
                    paths=m.prepare(c,14)
                    p,_=m.run(c,p,"fill",paths,8)
                    start=perf_counter()
                    zz,info=refresh(c,p,arm,paths,8)
                    stages[arm].append(perf_counter()-start)
                    measures=m.a.verify(data,c,zz)
                    times[arm].append(perf_counter()-t)
                    assert np.array_equal(p[2][m.SL],zz[2][m.SL])
                    row[arm]=dict(measures,**info)
                    outputs[arm]=zz
                assert all(row[k]["checks"]==row["old"]["checks"] for k in arms)
                assert all(np.allclose(outputs["refresh"][k],outputs["refreshall"][k],rtol=0.,atol=1.e-6)
                           for k in (2,4,5))
            for arm,v in times.items():
                row[arm]["seconds"]=median(v[1:])
                row[arm]["stage_seconds"]=median(stages[arm][1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,round(row["refresh"]["eur"]-row["old"]["eur"]),row["refresh"]["rescores"],row["refreshall"]["rescores"],flush=True)
    ans=dict(n=len(rows),checks=sum(r["old"]["checks"] for r in rows),
             refresh=sum(r["refresh"]["rescores"] for r in rows),refreshall=sum(r["refreshall"]["rescores"] for r in rows))
    for arm,base in (("refresh","old"),("refresh","refreshall")):
        d=ans[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","stage_seconds","mwh","off","checks"):
            v=np.asarray([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-8).sum()),higher=int((v>1.e-8).sum()))
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()