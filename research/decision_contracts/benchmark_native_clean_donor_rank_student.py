"""Distill verified interval ranking and program its exact fixed-score counterpart."""
from .benchmark_native_clean_donor_cover_rank import *
from torch import nn

H=24
F=14

@njit(cache=True)
def score_fixed(x,st,k,cap,avg,dt):
    # Fixed ReLU transition rows: p - cap, p_prev - stop, p_next - start.
    # Best interval uses a max-plus recurrence: prefix increment with weight +1,
    # remembered entry score via max(a,b) = b + ReLU(a-b). Boolean gates handle
    # non-coverability and start/stop status. No learned parameters here.
    p=x[m.T,k];u=x[m.U,k];pot=direct=prefix=0.
    entry=-np.inf
    n=len(p)
    for h in range(n):
        if u[h]>.5:
            tol=max(0.,min(cap[h],p[h]-st[k,m.TM]))
            direct+=tol*max(0.,avg[h])*dt
        if u[h]<.5 or max(0.,p[h]-cap[h])>m.EPS:
            entry=-np.inf;prefix=0.
            continue
        prev=st[k,m.TP] if h==0 else p[h-1]
        onprev=st[k,m.TU]>.5 if h==0 else u[h-1]>.5
        if not onprev or max(0.,prev-st[k,m.TD])<=m.EPS:
            start_reward=0. if onprev else st[k,m.TK]
            candidate=start_reward-prefix
            entry=candidate if not np.isfinite(entry) else entry+max(0.,candidate-entry)
        prefix+=p[h]*max(0.,avg[h])*dt
        if not np.isfinite(entry):continue
        loss=0.
        if h+1<n and u[h+1]>.5:
            if max(0.,p[h+1]-st[k,m.TS])>m.EPS:continue
            loss=st[k,m.TK]
        candidate=prefix+entry-loss
        pot+=max(0.,candidate-pot)
    return pot+.35*direct

def network():
    return nn.Sequential(nn.Flatten(),nn.Linear(H*F,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

def describe(c,x,f,k,r):
    offers,g=offers_sparse(x,f,c.st,c.costs,r,k,2)
    cap=offers.sum((0,1))
    avg=np.divide(g,cap,out=np.zeros_like(cap),where=cap>m.EPS)
    t=x[m.T,k];u=x[m.U,k];s=c.st[k];sc=max(float(t.max()),float(s[m.TM]),1.)
    z=np.stack([t/sc,u,cap/sc,avg/100.,
                np.full(H,s[m.TM]/sc),np.full(H,s[m.TR]/sc),
                np.full(H,s[m.TS]/sc),np.full(H,s[m.TD]/sc),
                np.r_[s[m.TP],t[:-1]]/sc,np.r_[s[m.TU],u[:-1]],
                np.full(H,np.log1p(s[m.TK]/1000.)),np.full(H,np.log1p(sc/10.)),
                np.arange(H)/(H-1),np.full(H,c.costs[0])],axis=-1).astype(np.float32)
    return cap,avg,z

def spec_scores(c,p,arm,paths,budget,net):
    if arm in ("old","cover"):return rerank(c,p,arm,paths,budget)
    x=p[2].copy();f=p[4].copy()
    cand=student.candidates(c,x,f,paths,32)
    if not cand:return p,dict(checks=0,accepted=0,off=0,mwh=0.,eligible=0)
    z=[];physical=[]
    for k,r in cand:
        if arm=="fixed":
            offers,g=offers_sparse(x,f,c.st,c.costs,r,k,2)
            cap=offers.sum((0,1))
            avg=np.divide(g,cap,out=np.zeros_like(cap),where=cap>m.EPS)
        else:
            cap,avg,feat=describe(c,x,f,k,r);z.append(feat)
        if arm!="student": physical.append(score_fixed(x,c.st,k,cap,avg,c.costs[0]))
    if arm!="fixed":
        with torch.inference_mode():
            pred=net(torch.from_numpy(np.stack(z))).numpy().ravel()
    if arm=="student": score=pred
    elif arm=="fixed": score=np.asarray(physical)
    else:
        phys=np.asarray(physical)
        score=phys*np.exp(.25*np.tanh(pred-np.log1p(phys/1.e4)))
    order=np.argsort(-score,kind="stable")[:budget]
    checks=acc=off=0;gain=shift=0.
    for i in order:
        k,r=cand[i]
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
    for k in ("checkpoint","dev","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--test",type=Path)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(871681)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    m.clean_offers=offers_sparse
    dev=json.loads(opt.dev.read_bytes())["test"];ids={r["scenario_id"] for r in dev}
    meta={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in dict(dev=opt.dev,code=Path(__file__),checkpoint=opt.checkpoint).items()}
    def prep(it):
        data,c,p,*_=m.build(net,recipes,rank,ck,dict(file=it["path"],uuid=it["scenario_id"]),[],m.CAP)
        p=m.finish(c,p);p,_=m.apply_bounded(c,p,[0.,100.,500.,2000.])
        paths=m.prepare(c,14)
        p,_=m.run(c,p,"fill",paths,8)
        return data,c,p,paths
    f=opt.out/"student.pt"
    if not f.exists():
        xs=[];ys=[]
        for i,it in enumerate(dev):
            out=opt.out/("train_"+it["scenario_id"]+".npz")
            if not out.exists():
                _,c,p,paths=prep(it)
                xx=[];yy=[]
                for k,r in student.candidates(c,p[2],p[4],paths,32):
                    cap,avg,z=describe(c,p[2],p[4],k,r)
                    ref=cover_score(p[2],c.st,k,cap,avg,c.costs[0])
                    ext=score_fixed(p[2],c.st,k,cap,avg,c.costs[0])
                    assert np.isclose(ref,ext,rtol=1.e-10,atol=1.e-6),(ref,ext)
                    xx.append(z);yy.append(np.log1p(ref/1.e4))
                tmp=out.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.savez(stream,z=np.asarray(xx).reshape(-1,H,F),y=np.asarray(yy))
                tmp.replace(out)
            with np.load(out) as d: xs.append(d["z"]);ys.append(d["y"])
            print("dev",i+1,len(xs[-1]),int(np.sum(ys[-1]>0)),flush=True)
        a=torch.tensor(np.concatenate(xs),dtype=torch.float32)
        y=torch.tensor(np.concatenate(ys),dtype=torch.float32)
        assert (y>0).any()
        st=network();optimizer=torch.optim.AdamW(st.parameters(),lr=.002)
        for _ in range(175):
            optimizer.zero_grad();pred=st(a).ravel()
            loss=((1.+(y>0).float())*(pred-y)**2).mean()
            loss.backward();optimizer.step()
        tmp=f.with_suffix(".tmp")
        torch.save(dict(meta=meta,weights=st.state_dict(),n=len(y),positive=int((y>0).sum())),tmp);tmp.replace(f)
    saved=torch.load(f,weights_only=True);assert saved["meta"]==meta
    print("training frozen",saved["n"],saved["positive"],flush=True)
    if not opt.test:return
    cases=json.loads(opt.test.read_bytes())["test"]
    assert ids.isdisjoint(it["scenario_id"] for it in cases)
    conf=opt.out/"protocol.json"
    frozen=json.dumps(dict(ids=[it["scenario_id"] for it in cases],
                           student=hashlib.sha256(f.read_bytes()).hexdigest()))
    if conf.exists():assert conf.read_text()==frozen
    else:conf.write_text(frozen)
    learner=network();learner.load_state_dict(saved["weights"]);learner.eval()
    rows=[];arms=("old","cover","student","fixed","both")
    for i,it in enumerate(cases):
        dst=opt.out/(it["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};times={arm:[] for arm in arms};stages={arm:[] for arm in arms}
            for repeat in range(3):
                j=(i+repeat)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter();data,c,p,paths=prep(it)
                    start=perf_counter()
                    zz,info=spec_scores(c,p,arm,paths,8,learner)
                    stages[arm].append(perf_counter()-start)
                    measures=m.a.verify(data,c,zz)
                    times[arm].append(perf_counter()-t)
                    assert np.array_equal(p[2][m.SL],zz[2][m.SL])
                    row[arm]=dict(measures,**info)
            assert all(row[k]["checks"]==row["old"]["checks"] for k in arms)
            for arm,v in times.items():
                row[arm]["seconds"]=median(v[1:])
                row[arm]["stage_seconds"]=median(stages[arm][1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["old"]["eur"]),row[k]["accepted"]) for k in arms[1:]],flush=True)
    ans=dict(n=len(rows),checks=sum(r["old"]["checks"] for r in rows))
    for arm,base in (("cover","old"),("student","cover"),("fixed","cover"),
                     ("both","cover"),("both","student"),("student","old"),("both","old")):
        d=ans[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","stage_seconds","mwh","off","checks"):
            v=np.asarray([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-8).sum()),higher=int((v>1.e-8).sum()))
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()