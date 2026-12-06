"""Local day-ahead thermal commitment contracts, no LP/MILP."""
from .benchmark_native_anticipation import (
    base,correct,signals,evaluate,get_models,build_uc_model,audit_physical,
    ROOT,metrics,TF,TK,SL,T,U,O,np,torch,nn,argparse,json,logging,perf_counter,Path
)

BUDGET=8
N=16

def local(c,b):
    need,cap,shared=signals(c,b);x=b[2];n,h=need.shape
    fuel=c.st[:,TF];cost=c.st[:,TK]; raw=[]
    system=need.sum(0)
    for w in (3,6,12):
        if w>h: continue
        def win(y):
            return np.lib.stride_tricks.sliding_window_view(y,w,axis=1)[:,::max(1,w//2),:]
        thermal=win(x[T]); ph=thermal.sum(2); active=win(x[U]).sum(2); use=win(need)
        over=win(np.maximum(0.,x[O])).sum(2); safe=win(shared).sum(2)
        ud=win(x[SL]).sum(2); system_window=win(np.broadcast_to(system,(n,h))).mean(2)
        j,v=np.nonzero((ph>1.e-6)&(active>=w*.5))
        for k,r in zip(j,v):
            a=int(r)*max(1,w//2);z=a+w
            e=ph[k,r]; u=use[k,r]
            notcovered=np.maximum(0.,np.minimum(thermal[k,r],u)).sum()
            coarsescore=(fuel[k]*e+over[k,r]*c.costs[6]-notcovered*max(0.,c.costs[1])-.5*cost[k])
            vals=[w/24.,a/24.,np.log1p(e),np.log1p(over[k,r]),np.log1p(safe[k,r]),np.log1p(u.max()),
                  np.log1p(u.sum()),np.log1p(ud[k,r]),np.log1p(fuel[k]),np.log1p(cost[k]),
                  np.log1p(cap[k,0]),np.log1p(system_window[k,r]),np.log1p(need[k].max()),np.log1p(need[k].mean()),
                  np.arcsinh(coarsescore/10000.),active[k,r]/w]
            raw.append(((int(k),a,z),vals,coarsescore))
    return ([x[0] for x in raw],np.asarray([x[1] for x in raw],np.float32).reshape(-1,N),np.array([x[2] for x in raw]))

def edit(c,ref,z,tr,contract):
    j,a,b=contract
    v=z.copy();v[j,a:b,0]=-1.5
    return evaluate(c,ref,v,tr)

def fit(net,rows):
    rng=np.random.default_rng(625);X=[];Y=[];counts=[]
    for i,r in enumerate(rows):
        _,c,b,z,tr=base(net,r);ref=correct(c,b,tr)
        menu,x,s=local(c,b)
        if not len(menu): continue
        order=np.argsort(-s,kind="stable")
        ix=np.r_[order[:24],rng.choice(order[24:],min(32,max(0,len(order)-24)),replace=False)]
        vals=np.asarray([max(0.,ref[0]-edit(c,ref,z,tr,menu[j])[0]) for j in ix])
        X.append(x[ix]);Y.append(np.log1p(vals/1000.));counts.append(int((vals>1.e-6).sum()))
        print("train",i+1,len(ix),counts[-1],flush=True)
    x=torch.tensor(np.concatenate(X));y=torch.tensor(np.concatenate(Y),dtype=torch.float32)
    mu=x.mean(0);sd=x.std(0).clamp_min(.005);x=(x-mu)/sd
    m=model();o=torch.optim.AdamW(m.parameters(),lr=.002)
    for _ in range(90):
        for j in torch.randperm(len(x)).split(128):
            yhat=m(x[j]).flatten()
            loss=((1.+(y[j]>0).float()*3)*nn.functional.smooth_l1_loss(yhat,y[j],reduction="none")).mean()
            o.zero_grad();loss.backward();o.step()
    return m.eval(),mu,sd,dict(train_cases=len(X),proposals=len(x),positive=sum(counts))

def model():
    return nn.Sequential(nn.Linear(N,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))

@torch.inference_mode()
def run(arm,c,b,z,tr,m,mu,sd):
    ref=correct(c,b,tr)
    if arm=="base":return ref,0
    menu,x,s=local(c,b)
    if arm=="learned" and len(menu):s=m((torch.tensor(x)-mu)/sd).flatten().numpy()
    order=np.argsort(-s,kind="stable")[:BUDGET]
    best=ref
    for j in order:
        q=edit(c,ref,z,tr,menu[j])
        if q[0]<best[0]-1.e-7: best=q
    return best,len(order)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--cohort",type=Path,default=ROOT/"native_ramp_v1/cohort.json")
    a.add_argument("--checkpoint",type=Path)
    opt=a.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.manual_seed(625);torch.set_num_threads(1);net,_=get_models()
    ck=opt.checkpoint or opt.out/"checkpoint.pt"
    if ck.exists():
        r=torch.load(ck,weights_only=True);m=model();m.load_state_dict(r["weights"]);m.eval()
        mu,sd,data=r["mu"],r["sd"],r["training"]
    else:
        p=json.loads((ROOT/"native_ramp_v1/cohort.json").read_bytes())["dev"]
        m,mu,sd,data=fit(net,p);torch.save(dict(weights=m.state_dict(),mu=mu,sd=sd,training=data),ck)
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        p=opt.out/(r["scenario_id"]+".json")
        if p.exists():rows.append(json.loads(p.read_bytes()));continue
        d,c,b,z,tr=base(net,r);m0=build_uc_model(d);rec=dict(r)
        for k in (("base","physical","learned") if i%2==0 else ("learned","physical","base")):
            ts=[]
            for _ in range(4):
                t=perf_counter();q,num=run(k,c,b,z,tr,m,mu,sd);ts.append(perf_counter()-t)
            rec[k]=dict(metrics(c,q,float(np.median(ts[1:]))),proposals=num,
                        on_hours=float(q[2][U].sum()),audit=audit_physical(d,q,model=m0))
        assert rec["physical"]["proposals"]==rec["learned"]["proposals"]
        tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(p)
        print("test",i+1,[(k,round(rec[k]["eur"]-rec["base"]["eur"])) for k in ("physical","learned")],flush=True)
        rows.append(rec)
    rep=dict(n=len(rows),training=data,budget=BUDGET,max_audit=max(r[k]["audit"] for r in rows for k in ("base","physical","learned")))
    for a,b in (("physical","base"),("learned","base"),("learned","physical")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","on_hours"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2));print(rep,flush=True)

if __name__=="__main__":main()

