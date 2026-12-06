"""Distill a ranking of the same tree-covered shutdown windows without solver labels."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from .benchmark_native_decoder import T,U,V,TM,TF,TK,SL
from .benchmark_native_storage_thermal_distill import encode

def pool(c,q,prog=False):
    x=q[2]
    cover=s.renewable_cover(x,q[4],c.topology)
    menu=s.candidates(c,q,cover)
    f=[]; left=[];right=[];score=[]
    for k,a,b in menu:
        p=x[T,k,a:b]
        pmin=c.st[k,TM]; fuel=c.st[k,TF]
        cov=cover[k,a:b]
        startup=c.st[k,TK]*(x[V,k,a:b].sum()-(0 if b==x.shape[2] else x[U,k,b]-x[V,k,b]))
        score.append(fuel*p.sum()+startup)
        f.append([a/24.,(b-a)/24.,np.log1p(p.sum()),np.log1p(pmin),np.log1p(fuel),
                  np.arcsinh(startup/1.e4),np.log1p(cov.min()),np.log1p(cov.mean()),
                  np.log1p(max(0.,(cov-p).min())),np.log1p(x[T,k].sum()),c.scale/1.e9])
        left.append(float(p.sum()))
        right.append(float(cov.sum()))
    ft,_=encode(np.asarray(f).reshape(-1,11),np.asarray(left),np.asarray(right),prog)
    return menu,ft,np.asarray(score)

def single(c,q,rr,ix,edit):
    k,a,b=edit
    z,f=q[2].copy(),q[4].copy()
    ok,g=s.attempt_path(z,f,k,a,b,c.st,c.costs,rr,ix)
    if ok and z[T].sum()<=q[2][T].sum()+1.e-7:
        return (q[0]+g,q[1],z,q[3],f,q[5]),max(0.,-g)
    return q,0.

def run(c,q,arm,m,mu,sd,cap):
    menu,F,score=pool(c,q,"programmed" in arm)
    if arm.startswith("student") and len(menu):
        with torch.inference_mode():
            score=m((torch.from_numpy(F)-mu)/sd).flatten().numpy()
    rr,ix=s.prepare(c,14)
    ans=q; wins=0
    for j in np.argsort(-score,kind="stable")[:cap]:
        k,a,b=menu[j]
        if not np.all(ans[2][U,k,a:b]>.5):continue
        ans,g=single(c,ans,rr,ix,menu[j])
        wins+=int(g>0.)
    return ans,wins,len(menu)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for n in ("cohort","checkpoint","out"):
        a.add_argument("--"+n,type=Path,required=True)
    a.add_argument("--cap",type=int,default=128)
    opt=a.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    train=opt.out/"train"
    train.mkdir(exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.manual_seed(85429);torch.set_num_threads(1)
    rng=np.random.default_rng(85429)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    co=json.loads(opt.cohort.read_bytes())
    X=[];Y=[]
    assert not {r["scenario_id"] for r in co["dev"]}&{r["scenario_id"] for r in co["test"]}
    for i,r in enumerate(co["dev"]):
        dst=train/(r["scenario_id"]+".npz")
        if not dst.exists():
            _,c,q=s.plan(net,recipes,rank,ck,r,"mixed")
            menu,F,score=pool(c,q)
            rr,ix=s.prepare(c,14)
            order=np.argsort(-score,kind="stable")
            tail=order[32:]
            ids=np.r_[order[:32],rng.choice(tail,min(32,len(tail)),replace=False)].astype(np.int64)
            gains=np.array([single(c,q,rr,ix,menu[j])[1] for j in ids])
            np.savez_compressed(dst,x=F[ids],y=np.log1p(gains/1000.))
        with np.load(dst) as f:
            X.append(f["x"]);Y.append(f["y"])
        print("train",i+1,flush=True)
    X=torch.from_numpy(np.concatenate(X)).float(); y=torch.from_numpy(np.concatenate(Y)).float()
    mu=X.mean(0);sd=X.std(0).clamp(min=.1)
    X=(X-mu)/sd
    model=nn.Sequential(nn.Linear(X.shape[1],24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
    optim=torch.optim.AdamW(model.parameters(),lr=.004)
    for _ in range(40):
        for j in torch.randperm(len(y)).split(128):
            optim.zero_grad()
            e=nn.functional.smooth_l1_loss(model(X[j]).flatten(),y[j],reduction="none")
            loss=(e*torch.where(y[j]>1.e-7,3.,1.)).mean()
            loss.backward()
            optim.step()
    model.eval()
    torch.save(dict(state=model.state_dict(),mu=mu,sd=sd),opt.out/"checkpoint.pt")
    rows=[]; arms=("physical","student","programmed","student_programmed")
    for i,r in enumerate(co["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=s.plan(net,recipes,rank,ck,r,"mixed")
        builder=d.build_uc_model(data)
        rec=dict(r)
        rec["base"]=dict(d.metrics(c,q,0.),audit=d.audit_physical(data,q,model=builder))
        k=i%len(arms)
        for arm in arms[k:]+arms[:k]:
            ts=[]
            for _ in range(4):
                t=perf_counter()
                z,n,eligible=run(c,q,arm,model,mu,sd,opt.cap)
                ts.append(perf_counter()-t)
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),moves=n,eligible=eligible,
                          audit=d.audit_physical(data,z,model=builder))
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print("test",i+1,[(a,rec[a]["moves"],round(rec[a]["eur"]-rec["base"]["eur"])) for a in arms],flush=True)
        rows.append(rec)
    rep={"n":len(rows),"cap":opt.cap,"train_rows":len(y),"train_positive":int((y>1.e-7).sum()),
         "max_audit":max(r[a]["audit"] for r in rows for a in ("base",)+arms)}
    for a,b in (("physical","base"),("student","physical"),("programmed","physical"),("student_programmed","student")):
        ab=rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            ab[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                       wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
