"""Learn which local contracts to try; arithmetic score, no reference solutions."""
from pathlib import Path
import argparse, hashlib, json
from time import perf_counter
import numpy as np
import torch
from torch import nn
from .benchmark_native_train import BASE, GROUPS, physics_anchor, split, GraphTime, predict
from .benchmark_native_decoder import D,S,W,R,T,U,N,H,O,SL, as_plan,dispatch,pack
from src.milp.scenario_loader import load_scenario_data

EPS=1e-6
# Each edit can touch two controls in the same multi-hour block.
TYPES=("down","deep","off","replace_hydro","nuclear","hydro","discharge","pumped","up")
K=12
ROUNDS=3

def untouched(root, old):
    blocked={p for rows in old.values() for _,p in rows}
    return [(g,p) for g in GROUPS for p in sorted((root/(g+"_criticality_scenarios")).glob("scenario_*.json"))
            if p not in blocked]

def choices(c,y,plan):
    q=plan[2]; nz,nt=q.shape[1:]
    zn=np.arange(nz)
    parent=np.full(nz,-1,int); cap=np.zeros(nz); orient=np.zeros(nz)
    routed=np.zeros((nz,nt))
    for j,k,l,sg,cp in c.topology:
        j,k,l=int(j),int(k),int(l)
        parent[j]=k; cap[j]=cp
        if l>=0: routed[j]=plan[4][l]*sg
        else: routed[j]=plan[5][1]-plan[5][0]
    outroom=cap[:,None]-routed
    localspill=q[O]+q[5]+q[7]
    near=np.zeros_like(q[SL]); nearex=np.zeros_like(near)
    for j,k in zip(c.src,c.dst):
        near[k]+=q[SL,j]
        nearex[k]+=localspill[j]
    bstock=q[15]; pstock=q[22]
    out=[]; features=[]; heuristic=[]
    for a,b in [(0,nt)]+[(s,min(nt,s+width)) for width in (4,8) for s in range(0,nt,width)]:
        ts=slice(a,b); length=b-a
        avg=lambda x:x[:,ts].mean(1)
        p=avg(q[T]); on=avg(q[U]); excess=avg(localspill)
        deficit=avg(q[SL]); locmax=q[SL,:,ts].max(1)
        head=avg(outroom); nr=avg(near); nx=avg(nearex)
        nuclear=avg(q[N]); hydro=avg(q[H]); stock=avg(q[19])
        x=c.st
        both=(p>1e-6)&(x[:,26]>1e-6)
        eligible=np.stack([p>1.e-6,p>1.e-6,on>.15,both,
                         x[:,9]-nuclear>1.,x[:,26]-hydro>1.,
                         (x[:,12]>1)&(avg(bstock)>1),
                         (x[:,19]>1)&(avg(pstock)>1),
                         (x[:,0]>1)&(locmax+nr>1.)],axis=-1)
        idx,knd=np.nonzero(eligible)
        if not len(idx): continue
        data=np.column_stack([p,on,excess,deficit,locmax,head,nr,nx,nuclear,hydro,stock,
             avg(bstock),avg(pstock),avg(c.dyn[:,:,D]),avg(c.dyn[:,:,S]+c.dyn[:,:,W]+c.dyn[:,:,R]),
             cap,x[:,0],x[:,1],x[:,2],x[:,6]*1000,x[:,7],x[:,8]/max(1,length),x[:,9],x[:,11],
             x[:,12],x[:,15],x[:,17],x[:,19],x[:,22],x[:,24],x[:,26],
             np.full(nz,c.costs[1]),np.full(nz,-c.costs[2]),np.full(nz,c.costs[3]),
             np.full(nz,c.costs[6]), np.full(nz,length*100),np.full(nz,a*50),np.full(nz,nz*10),
             q[T,:,a],q[T,:,b-1], (parent<0)*1000])
        data=np.sign(data)*np.log1p(np.abs(data)/100.)
        features.append(np.column_stack([data[idx],np.eye(len(TYPES))[knd]]))
        # Strong matched baseline: discounted direct fuel/overflow savings,
        # or value of deliverable energy where there is demand or room to export.
        value=np.minimum(c.costs[3], np.maximum(abs(c.costs[1]),abs(c.costs[2])))
        pt=np.maximum(p-x[:,1]*on,0.)
        avail=np.minimum(pt,excess)
        hdown=length*(x[:,7]*(avail-.25*np.maximum(0.,pt-excess))+c.costs[6]*avail)
        nrisk=deficit+nr/4
        ds=length*np.minimum(x[:,12],np.minimum(np.maximum(0.,avg(bstock)-x[:,17])/max(1,length),nrisk))*value
        ps=length*np.minimum(x[:,19],np.minimum(np.maximum(0.,avg(pstock)-x[:,24])/max(1,length),nrisk))*value
        nup=length*np.minimum(np.maximum(0,x[:,9]-nuclear),np.maximum(0,head+deficit))*np.maximum(0,value-x[:,11])
        hup=length*np.minimum(np.maximum(0,x[:,26]-hydro),np.minimum(np.maximum(0,head+deficit),stock/max(1,length)))*value
        hu=length*np.minimum(np.maximum(0,x[:,0]-p),nrisk)*np.maximum(0,c.costs[3]-x[:,7])
        h=np.stack([hdown*.65,hdown,hdown*.95+.1*x[:,8],hdown*.86+hup*.15,nup,hup,ds,ps,hu],-1)
        heuristic.extend(h[idx,knd]); out.extend((int(j),a,b,int(k)) for j,k in zip(idx,knd))
    return out, np.concatenate(features).astype(np.float32) if features else np.empty((0,50),np.float32),np.asarray(heuristic)

def apply(y,e):
    j,a,b,k=e; t=y.copy(); s=t[j,a:b]
    if k==0: s[:,1]-=.22
    if k==1: s[:,1]-=.52
    if k==2: s[:,0]=-.9
    if k==3: s[:,1]-=.42; s[:,5]+=.95
    if k==4: s[:,4]+=.38
    if k==5: s[:,5]+=.95
    if k==6: s[:,2]-=.40
    if k==7: s[:,3]-=.40
    if k==8: s[:,0]=.95; s[:,1]+=.40
    return np.clip(t,-1.5,1.5)

def safe(p,q,strict=False):
    return q[1]<=p[1]+EPS and q[0]<p[0]-EPS and (
        not strict or np.all(q[2][SL]<=p[2][SL]+EPS))

def rank(h):
    return np.argsort(-h,kind="stable")

def step(c,y,p,edits,order,k,strict=False):
    by,bp=y,p
    for i in order[:k]:
        z=apply(y,edits[i]); q=dispatch(c,z)
        if safe(p,q,strict) and q[0]<bp[0]:
            by,bp=z,q
    return by,bp,min(k,len(order))

def audit_physical(d,result,*,model=None):
    # Load original constraint expressions only: evaluate() does not call any solver.
    from .benchmark_low_transfer import evaluate
    e=evaluate(d,as_plan(result),model=model)
    if e["infeasibilities"] or not np.isclose(e["objective"],result[0],rtol=1.e-9,atol=1.e-4):
        raise AssertionError((e["infeasibilities"],e["objective"],result[0]))
    return e["max_violation"]

def dataset(rows,rng,budget):
    xx=[]; zz=[]
    for n,(g,p) in enumerate(rows):
        c=pack(load_scenario_data(p)); y,q=physics_anchor(c)
        for stage in range(2):
            edits,x,h=choices(c,y,q)
            if not len(edits): continue
            best_y,best_q=y,q
            top=rank(h)[:budget//2]
            ids=np.unique(np.r_[top,rng.choice(len(edits),size=min(budget//2,len(edits)),replace=False)])
            # log1p of percentage normalized daily value; zero means no profitable safe edit.
            scale=max(100.,c.scale*.0001)
            lab=[]
            for i in ids:
                z=apply(y,edits[i]); t=dispatch(c,z)
                lab.append(np.log1p((q[0]-t[0])/scale) if safe(q,t) else 0.)
                if safe(q,t) and t[0]<best_q[0]: best_y,best_q=z,t
            xx.append(x[ids]); zz.append(np.array(lab,dtype=np.float32))
            y,q=best_y,best_q
    return torch.from_numpy(np.concatenate(xx)),torch.from_numpy(np.concatenate(zz))

def run_rank(c,model,method,k=K,rounds=ROUNDS,return_signals=False):
    y,q=physics_anchor(c); budget=0
    strict=method.endswith("_point")
    method=method.removesuffix("_point")
    for _ in range(rounds):
        edits,x,h=choices(c,y,q)
        if not len(edits): break
        if method=="net":
            with torch.no_grad(): h=model(torch.from_numpy(x)).ravel().numpy()
        elif method=="hybrid":
            with torch.no_grad(): s=model(torch.from_numpy(x)).ravel().numpy()
            # Match evaluations exactly: half of top-ranked slots from each method.
            both=np.stack([rank(h),rank(s)],axis=1).ravel()
            _,first=np.unique(both,return_index=True)
            indices=both[np.sort(first)]; h=np.zeros(len(edits)); h[indices]=np.arange(len(edits),0,-1)
        y,q,n=step(c,y,q,edits,rank(h),k,strict); budget+=n
    return (q,budget,y) if return_signals else (q,budget)

def median(v): return float(np.median(v))
def measure(rows,model,methods,audit,frozen):
    out=[]
    for i,(g,p) in enumerate(rows):
        d=load_scenario_data(p); c=pack(d); _,b=physics_anchor(c)
        record=dict(group=g,path=str(p),scenario_id=d.scenario_id,zones=len(d.zones),
                    base=dict(eur=b[0],ue=b[1]), scale=c.scale)
        for method in methods:
            start=perf_counter()
            if method=="frozen_guard":
                with torch.no_grad(): y=predict(frozen,c).numpy()
                q=dispatch(c,y); k=1
                if not safe(b,q): q=b
            else:
                q,k=run_rank(c,model,method)
            elapsed=(perf_counter()-start)*1000.
            assert q[0]<=b[0]+EPS and q[1]<=b[1]+ROUNDS*EPS
            record[method]=dict(eur=q[0],ue=q[1],decodes=k,rank_ms=elapsed,
                                added_ue_zone_hours=int(np.count_nonzero(q[2][SL]>b[2][SL]+EPS)),
                                worst_added_ue_zone_hour=float(np.maximum(q[2][SL]-b[2][SL],0.).max())*c.costs[0],
                                max_violation=audit_physical(d,q) if audit and (i%20 in (0,10,19)) and method in ("net","net_point") else None)
        out.append(record)
    return out

def report(rows,methods):
    by={}
    for g in GROUPS:
        v=[r for r in rows if r["group"]==g]
        if not v: continue
        by[g]=dict(n=len(v),arms={})
        for m in methods:
            control="rule_point" if m.endswith("_point") else "rule"
            by[g]["arms"][m]=dict(gain=median([r["base"]["eur"]-r[m]["eur"] for r in v]),
                       gain_vs_rule=median([r[control]["eur"]-r[m]["eur"] for r in v]),
                       wins_vs_rule=sum(r[m]["eur"]<r[control]["eur"]-EPS for r in v),
                       jointly_beats_rule=sum(r[m]["eur"]<r[control]["eur"]-EPS and r[m]["ue"]<=r[control]["ue"]+EPS for r in v),
                       losses_vs_rule=sum(r[m]["eur"]>r[control]["eur"]+EPS for r in v),
                       improved_anchor=sum(r[m]["eur"]<r["base"]["eur"]-EPS for r in v),
                       ue=median([r[m]["ue"] for r in v]),base_ue=median([r["base"]["ue"] for r in v]),
                       n_increased_in_any_zone_hour=sum(r[m]["added_ue_zone_hours"]>0 for r in v),
                       decodes=median([r[m]["decodes"] for r in v]),ms=median([r[m]["rank_ms"] for r in v]),
                       worst_violation=max((r[m]["max_violation"] for r in v if r[m]["max_violation"] is not None),default=None))
    return by

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--audit",action="store_true")
    p.add_argument("--frozen",type=Path)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1); torch.manual_seed(11034)
    rng=np.random.default_rng(11034)
    old=split()
    test=untouched(BASE,old)
    assert len(test)==60 and len(old["train"])==192
    scorepath=args.out/"checkpoint.pt"
    if not scorepath.exists():
        # Warm JIT and build train labels without loading any solver output.
        x,z=dataset(old["train"],rng,96)
        print(f"Training examples={len(z)}; profitable service-preserving edits={int((z>0).sum())}",flush=True)
        model=nn.Sequential(nn.Linear(x.shape[1],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
        opt=torch.optim.AdamW(model.parameters(),lr=.002)
        for epoch in range(20):
            for i in torch.randperm(len(z)).split(384):
                y=model(x[i]).ravel()
                loss=((y-z[i]).square()*(1.+z[i])).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        # Predeclared rule and learned ranking; hybrid is reported as an additional ablation.
        torch.save(dict(state=model.state_dict(),nfeatures=x.shape[1],samples=len(z),positive=int((z>0).sum())),scorepath)
    else:
        ck=torch.load(scorepath,weights_only=True)
        model=nn.Sequential(nn.Linear(ck["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
        model.load_state_dict(ck["state"])
    model.eval()
    methods=("rule","net","hybrid","rule_point","net_point")
    frozen=None
    if args.frozen:
        cfg=torch.load(args.frozen,weights_only=True)
        frozen=GraphTime(guided=cfg.get("guided",False),residual=cfg.get("residual",False))
        frozen.load_state_dict(cfg["state"]); frozen.eval()
        methods+=("frozen_guard",)
    cohort=measure(test,model,methods,args.audit,frozen)
    result=dict(test=cohort,summary=report(cohort,methods),budget=dict(trials_per_round=K,rounds=ROUNDS),audit=args.audit)
    (args.out/"evaluation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result["summary"],indent=2),flush=True)

if __name__=="__main__": main()



