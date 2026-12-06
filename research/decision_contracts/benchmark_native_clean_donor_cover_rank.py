"""Rank fossil targets by fully coverable shutdown windows at equal checks."""
from .benchmark_native_clean_donor_offer_fast import *

@njit(cache=True)
def cover_score(x,st,k,cap,avg,dt):
    p=x[m.T,k];u=x[m.U,k]
    H=len(p)
    direct=0.
    potential=0.
    for h in range(H):
        if u[h]>.5:
            direct+=max(0.,min(cap[h],p[h]-st[k,m.TM]))*max(0.,avg[h])*dt
    for start in range(H):
        if u[start]<.5 or cap[start]+m.EPS<p[start]:continue
        prev=st[k,m.TP] if start==0 else p[start-1]
        onprev=st[k,m.TU]>.5 if start==0 else u[start-1]>.5
        if onprev and prev>st[k,m.TD]+m.EPS:continue
        value=0.
        for end in range(start,H):
            if u[end]<.5 or cap[end]+m.EPS<p[end]:break
            value+=p[end]*max(0.,avg[end])*dt
            extra=0.
            if end+1<H and u[end+1]>.5:
                if p[end+1]>st[k,m.TS]+m.EPS:continue
                extra+=st[k,m.TK]
            if not onprev:extra-=st[k,m.TK]
            potential=max(potential,value-extra)
    return max(0.,potential)+direct*.35

def rerank(c,p,arm,paths,budget):
    if arm=="old":return m.mixed(c,p,"surplus",paths,budget)
    x=p[2].copy();f=p[4].copy()
    cand=student.candidates(c,x,f,paths,32)
    scored=[]
    for i,(k,r) in enumerate(cand):
        offers,g=offers_sparse(x,f,c.st,c.costs,r,k,2)
        cap=offers.sum((0,1))
        avg=np.divide(g,cap,out=np.zeros_like(cap),where=cap>m.EPS)
        score=cover_score(x,c.st,k,cap,avg,c.costs[0])
        scored.append((-score,i,k,r))
    checks=acc=off=0;gain=shift=0.
    for _,_,k,r in sorted(scored)[:budget]:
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
        for path,part in zip(r,actual):
            j=int(path[0,0]);x[m.O,j]-=part[0]
            x[m.WW,j]-=part[1];x[m.WI,j]+=part[1]
            x[m.SW,j]-=part[2];x[m.SO,j]+=part[2]
            dj=part.sum(0)
            for h in np.flatnonzero(dj>0.):m.send_path(f,path,int(h),dj[h])
        gain+=savings;shift+=c.costs[0]*d.sum()
        off+=int(np.sum(before&(status<.5)));acc+=1
    return (p[0]-gain,p[1],x,p[3],f,p[5]),dict(checks=checks,accepted=acc,off=off,mwh=shift,eligible=len(cand))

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
    for i,it in enumerate(cases):
        dst=opt.out/(it["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};times={arm:[] for arm in ("old","cover")}
            count={arm:[] for arm in times};stages={arm:[] for arm in times}
            for repeat in range(4):
                outputs={}
                order=("old","cover") if (i+repeat)%2==0 else ("cover","old")
                for arm in order:
                    nfast=0
                    t=perf_counter()
                    data,c,p,*_=m.build(net,recipes,rank,ck,dict(file=it["path"],uuid=it["scenario_id"]),[],m.CAP)
                    p=m.finish(c,p);p,_=m.apply_bounded(c,p,[0.,100.,500.,2000.])
                    paths=m.prepare(c,14)
                    p,_=m.run(c,p,"fill",paths,8)
                    start=perf_counter()

                    zz,info=rerank(c,p,arm,paths,8)

                    stages[arm].append(perf_counter()-start)
                    measures=m.a.verify(data,c,zz)
                    times[arm].append(perf_counter()-t)
                    count[arm].append(nfast)
                    row[arm]=dict(measures,**info)
                    outputs[arm]=zz
                base,alt=outputs["old"],outputs["cover"]
                same=all(np.allclose(base[k],alt[k],rtol=0.,atol=1.e-6) for k in (2,4,5))
                assert np.array_equal(base[2][m.SL],alt[2][m.SL])
                row["same_plan"]=same
                row["fast_certificates"]=row["cover"]["eligible"]
            for arm,v in times.items():
                row[arm]["seconds"]=median(v[1:])
                row[arm]["stage_seconds"]=median(stages[arm][1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,row["same_plan"],row["fast_certificates"],row["old"]["checks"],flush=True)
    ans=dict(n=len(rows),same=sum(r["same_plan"] for r in rows),
             fast=sum(r["fast_certificates"] for r in rows),checks=sum(r["old"]["checks"] for r in rows))
    for k in ("eur","ens","direct_co2_t","seconds","stage_seconds"):
        v=np.asarray([r["cover"][k]-r["old"][k] for r in rows])
        ans[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                    lower=int((v< -1.e-8).sum()),higher=int((v>1.e-8).sum()))
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()