"""Learn discrete per-hour donor-pool corrections; reject invalid raw trajectories."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch import nn
from numba import njit

from . import benchmark_native_clean_donor_mix as m

H=24
W=13
BUDGET=8
F=12

def candidates(c,x,f,paths,limit):
    rr,ix=paths
    groups={}
    for _,k,ri in sorted(m.clean_rank(x,f,c.st,c.costs,rr,ix)):
        if k not in groups:groups[k]=[]
        src=int(rr[ri,0,0])
        if all(int(rr[i,0,0])!=src for i in groups[k]):
            groups[k].append(ri)
    return [(k,rr[np.asarray(v[:4])]) for k,v in list(groups.items())[:limit]]

def network():
    # Flatten the 24-hour episode to expose intertemporal constraints.
    return nn.Sequential(nn.Flatten(),nn.Linear(H*F,128),nn.SiLU(),
                         nn.Linear(128,96),nn.SiLU(),nn.Linear(96,H*W),nn.Unflatten(1,(H,W)))

def describe(c,x,f,k,paths,mode):
    offers,g=m.clean_offers(x,f,c.st,c.costs,paths,k,mode)
    cap=offers.sum((0,1))
    avg=np.divide(g,cap,out=np.zeros_like(cap),where=cap>m.EPS)
    t=x[m.T,k];u=x[m.U,k];sc=max(float(t.max()),float(c.st[k,m.TM]),1.)
    z=np.stack([t/sc,u,cap/sc,avg/100.,
                np.full(H,c.st[k,m.TM]/sc),np.full(H,c.st[k,m.TR]/sc),
                np.full(H,c.st[k,m.TS]/sc),np.full(H,c.st[k,m.TD]/sc),
                np.r_[c.st[k,m.TP],t[:-1]]/sc,np.r_[c.st[k,m.TU],u[:-1]],
                offers[:,3].sum(0)/sc,np.arange(H)/(H-1)],axis=-1).astype(np.float32)
    return offers,cap,avg,z

def labels(c,x,k,cap,avg):
    d,status=m.choose(x,c.st,k,cap,avg,c.costs[0])
    mx=np.maximum(0.,np.minimum(cap,x[m.T,k]-c.st[k,m.TM]))
    frac=np.divide(d,mx,out=np.zeros_like(d),where=mx>m.EPS)
    z=np.clip(np.rint(frac*(W-2)),0,W-2).astype(np.int64)
    z[(x[m.U,k]>.5)&(status<.5)]=W-1
    return z

@njit(cache=True)
def candidate_from_logits(logits,capacity,t,u,thmin,programmed):
    # Analytic ReLU min cell, with nonnegative inputs (a,b), copied over all hours.
    # This instantiates the output-mask hinge with no learned weights.
    label=np.zeros(H,np.int64)
    for h in range(H):
        if u[h]<.5:continue
        row=logits[h].copy()
        if programmed:
            a=max(0.,capacity[h]);b=max(0.,t[h])
            cover=max(0.,a)-max(0.,a-b)
            if cover+1.e-7<t[h]:row[W-1]=-np.inf
            if min(a,t[h]-thmin)<=1.e-7:row[1:W-1]=-np.inf
        label[h]=np.argmax(row)
    return label

@njit(cache=True)
def validate_indices(x,s,k,cap,avg,idx,dt):
    # No dynamic-programming teacher at inference; a bad raw correction is rejected.
    p0=s[k,m.TP];u0=s[k,m.TU]>.5
    ds=np.zeros(H);us=np.zeros(H);vs=np.zeros(H);g=0.
    for h in range(H):
        t=x[m.T,k,h]; b=x[m.U,k,h]>.5
        a=idx[h] if b else 0
        if a==W-1:
            if cap[h]+m.EPS<t:return False,ds,us,vs,0.
            p,u=0.,False
        else:
            p=t-max(0.,min(cap[h],t-s[k,m.TM]))*a/(W-2);u=b
        if u and u0 and abs(p-p0)>s[k,m.TR]+m.EPS:return False,ds,us,vs,0.
        if u and not u0 and p>s[k,m.TS]+m.EPS:return False,ds,us,vs,0.
        if not u and u0 and p0>s[k,m.TD]+m.EPS:return False,ds,us,vs,0.
        us[h]=u;vs[h]=u and not u0;ds[h]=t-p
        g+=ds[h]*dt*avg[h]+s[k,m.TK]*(x[m.V,k,h]-vs[h])
        p0,u0=p,u
    return True,ds,us,vs,g

def student_plan(c,p,paths,student,mode,programmed):
    x=p[2].copy();f=p[4].copy()
    cand=candidates(c,x,f,paths,BUDGET)
    g=0.;accept=proposed=reject=0
    for k,r in cand:
        offers,cap,avg,z=describe(c,x,f,k,r,mode)
        with torch.inference_mode(): pred=student(torch.from_numpy(z[None]))[0].numpy()
        idx=candidate_from_logits(pred,cap,x[m.T,k],x[m.U,k],c.st[k,m.TM],programmed)
        if not np.any(idx):continue
        proposed+=1
        good,d,u,v,gross=validate_indices(x,c.st,k,cap,avg,idx,c.costs[0])
        if not good:
            reject+=1;continue
        if gross<=m.EPS or d.sum()<=m.EPS:continue
        x[m.T,k]-=d;x[m.U,k]=u;x[m.V,k]=v
        actual=offers*np.divide(d,cap,out=np.zeros_like(cap),where=cap>m.EPS)
        assert np.allclose(actual.sum((0,1)),d,atol=m.EPS)
        for path,part in zip(r,actual):
            j=int(path[0,0]);x[m.O,j]-=part[0]
            x[m.WW,j]-=part[1];x[m.WI,j]+=part[1]
            x[m.SW,j]-=part[2];x[m.SO,j]+=part[2]
            x[m.N,j]+=part[3]
            dj=part.sum(0)
            for h in np.flatnonzero(dj>0.):m.send_path(f,path,int(h),dj[h])
        g+=gross;accept+=1
    return (p[0]-g,p[1],x,p[3],f,p[5]),dict(checks=len(cand),accepted=accept,proposed=proposed,rejected=reject)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("dev","checkpoint","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--test",type=Path)
    parser.add_argument("--mode",choices=("surplus","mixed"),default="mixed")
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(871678);torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    mode={"surplus":2,"mixed":3}[opt.mode]
    def prep(it):
        data,c,p,*_=m.build(net,recipes,rank,ck,dict(file=it["path"],uuid=it["scenario_id"]),[],m.CAP)
        p=m.finish(c,p);p,_=m.apply_bounded(c,p,[0.,100.,500.,2000.])
        paths=m.prepare(c,14)
        p,_=m.run(c,p,"fill",paths,BUDGET)
        return data,c,p,paths
    dev=json.loads(opt.dev.read_bytes())["test"]; ids={r["scenario_id"] for r in dev}
    meta={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in
          dict(dev=opt.dev,code=Path(__file__),checkpoint=opt.checkpoint,teacher=Path(m.__file__)).items()}
    meta["mode"]=mode
    f=opt.out/"student.pt"
    if not f.exists():
        xs=[];ys=[]
        for i,it in enumerate(dev):
            out=opt.out/("train_"+it["scenario_id"]+".npz")
            if not out.exists():
                _,c,p,paths=prep(it)
                xx=[];yy=[]
                for k,r in candidates(c,p[2],p[4],paths,32):
                    _,cap,avg,z=describe(c,p[2],p[4],k,r,mode)
                    y=labels(c,p[2],k,cap,avg)
                    good,d,u,v,gain=validate_indices(p[2],c.st,k,cap,avg,y,c.costs[0])
                    assert good
                    if gain<=m.EPS or d.sum()<=m.EPS:y=np.zeros_like(y)
                    xx.append(z);yy.append(y)
                tmp=out.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.savez(stream,z=np.asarray(xx).reshape(-1,H,F),y=np.asarray(yy).reshape(-1,H))
                tmp.replace(out)
            with np.load(out) as d: xs.append(d["z"]);ys.append(d["y"])
            print("dev",i+1,len(xs[-1]),int(np.sum(ys[-1]>0)),flush=True)
        a=torch.tensor(np.concatenate(xs),dtype=torch.float32)
        y=torch.tensor(np.concatenate(ys),dtype=torch.long)
        assert (y>0).any(),"No positive correction traces"
        st=network();optimizer=torch.optim.AdamW(st.parameters(),lr=.002)
        weights=torch.tensor([1.]+[3.]*(W-2)+[4.])
        for _ in range(150):
            optimizer.zero_grad();pred=st(a)
            loss=nn.functional.cross_entropy(pred.reshape(-1,W),y.flatten(),weight=weights)
            loss.backward();optimizer.step()
        tmp=f.with_suffix(".tmp")
        torch.save(dict(meta=meta,weights=st.state_dict(),n=len(y),positive=int((y>0).sum())),tmp);tmp.replace(f)
    saved=torch.load(f,weights_only=True);assert saved["meta"]==meta
    print("training frozen",saved["n"],saved["positive"],flush=True)
    if not opt.test:return
    test=json.loads(opt.test.read_bytes())["test"]
    assert ids.isdisjoint(it["scenario_id"] for it in test)
    protocol=opt.out/"test_protocol.json"
    frozen=json.dumps(dict(ids=[it["scenario_id"] for it in test],student=hashlib.sha256(f.read_bytes()).hexdigest()))
    if protocol.exists():assert protocol.read_text()==frozen
    else:protocol.write_text(frozen)
    student=network();student.load_state_dict(saved["weights"]);student.eval()
    rows=[];arms=("base","teacher","student","programmed")
    for i,it in enumerate(test):
        dst=opt.out/(it["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};times={arm:[] for arm in arms}
            for repeat in range(3):
                j=(i+repeat)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter();data,c,p,paths=prep(it)
                    if arm=="base":zz,info=p,dict(checks=0,accepted=0)
                    elif arm=="teacher":zz,info=m.mixed(c,p,opt.mode,paths,BUDGET)
                    else:zz,info=student_plan(c,p,paths,student,mode,arm=="programmed")
                    assert np.array_equal(zz[2][m.SL],p[2][m.SL])
                    measures=m.a.verify(data,c,zz)
                    times[arm].append(perf_counter()-t)
                    row[arm]=dict(measures,**info)
            for k,tm in times.items():row[k]["seconds"]=median(tm[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print("test",i+1,[(round(row[k]["eur"]-row["base"]["eur"]),row[k]["accepted"]) for k in arms],flush=True)
    rep={"n":len(rows)}
    for arm,base in (("teacher","base"),("student","teacher"),("programmed","student"),("programmed","teacher"),("programmed","base")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","accepted"):
            v=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()