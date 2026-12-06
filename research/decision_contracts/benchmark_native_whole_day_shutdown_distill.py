"""Distill audited physical shutdown masks, not MILP actions."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .benchmark_native_whole_day_clean_commitment import (
    a,build,CAP,EPS,T,U,V,Q,PQ,DB,SL,TC,TM,TR,TS,TD,TP,TU,TK,TF,
    trajectory,prepare,renewable_cover,route_deltas)
from .native_minimum_thermal_trajectory import minimum_ramp_trajectory

H=24
BUDGET=16

def network():
    return nn.Sequential(nn.Flatten(),nn.Linear(H*12,96),nn.SiLU(),
                         nn.Linear(96,64),nn.SiLU(),nn.Linear(64,H))

def features(p,on,spare,s):
    cap=max(s[TC],1.)
    static=np.broadcast_to([s[k]/cap for k in (TM,TR,TS,TD,TP)]+[s[TU],s[TK]/max(1.,cap*s[TF])],(H,7))
    return np.column_stack((p/cap,on,np.clip(spare/cap,0,3),
                           np.clip((spare-p)/cap,-1,2),np.linspace(0,1,H),static)).astype(np.float32)

def mask_physical(old,p,spare,min_length):
    m=(old>.5)&(p<=spare+EPS)
    edges=np.r_[0,np.flatnonzero(m[:-1]!=m[1:])+1,H]
    for l,h in zip(edges[:-1],edges[1:]):
        if m[l] and h-l<min_length:m[l:h]=False
    return (old>.5)&~m

def one(c,x,f,k,target,mask,paths):
    if np.max(x[T,k]-target)<=EPS:return None
    prev=np.r_[c.st[k,TU]>.5,mask[:-1]>.5]
    start=(mask>.5)&~prev
    xx,ff=x.copy(),f.copy()
    ok,gain=route_deltas(xx,ff,c.st,c.costs,*paths,k,-1,-1,target)
    gain+=c.st[k,TK]*(np.sum(x[V,k])-np.sum(start))
    if not ok or gain<=EPS:return None
    xx[U,k]=mask
    xx[V,k]=start
    return xx,ff,gain

def apply(c,base,arm,student=None,trace=None):
    x,f=base[2],base[4]
    paths=prepare(c,14)
    v=renewable_cover(x,f,c.topology)
    merit=(np.minimum(x[T],v)*(c.st[:,TF,None]+max(0.,c.costs[4]))).sum(1)
    units=[int(k) for k in np.argsort(-merit,kind="stable") if merit[k]>EPS][:BUDGET]
    total=0.;off=0;picks=0;mask_checks=0
    for k in units:
        p,on=x[T,k],x[U,k]
        spare=renewable_cover(x,f,c.topology)[k]
        s=c.st[k]
        feat=features(p,on,spare,s)
        best=None
        if arm=="teacher":
            target,mask=trajectory(p,on,spare,s,c.costs[0],True)
            best=one(c,x,f,k,target,mask,paths)
            label=(on>.5)&(mask<.5) if best is not None else np.zeros(H,bool)
            if trace is not None:trace.append((feat,label,(on>.5).copy()))
            mask_checks+=1
        else:
            if arm.startswith("student"):
                scores=student(torch.from_numpy(feat[None])).detach().numpy()[0]
                masks=[(on>.5)&~((scores>t)&(p<=spare+EPS)) for t in (0.,.75,1.5)]
            else:
                masks=[mask_physical(on,p,spare,j) for j in (1,2,4)]
            masks.append(on>.5)
            # Fixed four proposed masks maximum; the student never calls the teacher DP.
            seen=set()
            for mask in masks:
                key=mask.tobytes()
                if key in seen:continue
                seen.add(key);mask_checks+=1
                ok,target=minimum_ramp_trajectory(p,on,spare,mask,s,arm.endswith("fixed"))
                if not ok:continue
                trial=one(c,x,f,k,target,mask,paths)
                if trial is not None and (best is None or trial[2]>best[2]+EPS):
                    best=trial
        if best is not None:
            xx,f,delta=best
            off+=int(np.sum((x[U,k]>.5)&(xx[U,k]<.5)))
            x=xx;total+=delta;picks+=1
    return (base[0]-total,base[1],x,base[3],f,base[5]),dict(probed=len(units),mask_checks=mask_checks,off_hours=off,picks=picks)

def cohorts(path):
    rr=json.loads(path.read_bytes())["test"]
    assert rr and len({r["scenario_id"] for r in rr})==len(rr)
    return rr

def key(row):
    return dict(uuid=row["scenario_id"],file=row["path"])

def fit(train,run,out):
    fn=out/"student.pt"
    trlog=out/"training.json"
    if fn.exists():
        rec=json.loads(trlog.read_bytes())
        assert rec["ids"]==[r["scenario_id"] for r in train]
        m=network()
        m.load_state_dict(torch.load(fn,weights_only=True))
        return m.eval()
    torch.manual_seed(871663)
    mask_x=[];mask_y=[];mask_old=[];valid=[]
    for i,r in enumerate(train):
        data,c,p,*_=run(key(r))
        trace=[]
        z,_=apply(c,p,"teacher",trace=trace)
        if i%6==0:a.verify(data,c,z)
        for x,y,u in trace:
            mask_x.append(x);mask_y.append(y);mask_old.append(u);valid.append(i%5==0)
    x=torch.tensor(np.array(mask_x))
    y=torch.tensor(np.array(mask_y),dtype=torch.float32)
    u=torch.tensor(np.array(mask_old))
    va=torch.tensor(valid);tr=~va
    assert va.any() and (y[tr]>0).any()
    weight=min(12.,float(u[tr].sum()/max(1.,y[tr].sum())-1.))
    m=network()
    o=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.005)
    best=float("inf");state=None
    def loss(ids):
        pred=m(x[ids]);target=y[ids];eligible=u[ids]
        raw=F.binary_cross_entropy_with_logits(pred,target,pos_weight=torch.tensor(weight),reduction="none")
        return (raw*eligible).sum()/eligible.sum().clamp_min(1)
    for epoch in range(75):
        o.zero_grad();loss(tr).backward();o.step()
        with torch.no_grad():s=float(loss(va))
        if s<best:
            best=s;state={k:v.detach().clone() for k,v in m.state_dict().items()}
    assert state is not None
    m.load_state_dict(state)
    rec=dict(ids=[r["scenario_id"] for r in train],n=len(x),positive=int(y.sum()),online=int(u.sum()),
             validation_loss=best,validation_positive=int(y[va].sum()))
    trlog.write_text(json.dumps(rec,indent=2))
    torch.save(state,fn)
    print("training",rec["n"],rec["positive"],flush=True)
    return m.eval()

def main():
    parser=ArgumentParser(description=__doc__)
    for k in ("train","test","checkpoint","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args()
    train,test=cohorts(opt.train),cohorts(opt.test)
    assert not {p["scenario_id"] for p in train}&{p["scenario_id"] for p in test}
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    protocol={k:sha256(p.read_bytes()).hexdigest() for k,p in
              dict(train=opt.train,test=opt.test,checkpoint=opt.checkpoint,code=Path(__file__)).items()}
    lock=opt.out/"protocol.json"
    if lock.exists():assert json.loads(lock.read_bytes())==protocol
    else:lock.write_text(json.dumps(protocol))
    ck=torch.load(opt.checkpoint,weights_only=True)
    model=a.d.rank_model();model.load_state_dict(ck["weights"]);model.eval()
    net,recipes=a.d.get_models()
    run=lambda r:build(net,recipes,model,ck,r,[],CAP)
    student=fit(train,run,opt.out)
    arms=("teacher","physical","student","student_fixed")
    rows=[]
    for i,it in enumerate(test):
        uid=it["scenario_id"]
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};ts={arm:[] for arm in arms}
            for repeat in range(3):
                j=(i+repeat)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter()
                    data,c,p,bm,*_=run(key(it))
                    z,info=apply(c,p,arm,student)
                    assert all(np.array_equal(z[2][k],p[2][k]) for k in (SL,Q,PQ,DB))
                    result=a.verify(data,c,z)
                    ts[arm].append(perf_counter()-t)
                    digest=sha256()
                    for arr in z[2:]:digest.update(arr.tobytes())
                    row[arm]=dict(result,**info,digest=digest.hexdigest())
                    assert result["eur"]<=bm["eur"]+1.e-5
            for arm in arms:row[arm]["seconds"]=median(ts[arm][1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["teacher"]["eur"]),row[k]["off_hours"]) for k in arms],flush=True)
    report=dict(n=len(rows),fixed_same_plan=sum(r["student"]["digest"]==r["student_fixed"]["digest"] for r in rows))
    for arm,base in (("student","teacher"),("student","physical"),("student_fixed","student"),("physical","teacher")):
        d=report[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","probed","off_hours","mask_checks"):
            x=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),total=float(x.sum()),
                      lower=int((x< -1.e-6).sum()),higher=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
