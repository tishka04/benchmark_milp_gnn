"""Decode student logits through fixed physics gates without teacher optimization."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from numba import njit

from . import benchmark_native_clean_donor_student as student
from . import benchmark_native_clean_donor_mix as m
H,W,BUDGET=student.H,student.W,student.BUDGET

@njit(cache=True)
def relu_cost(p,prev,new,old,pars):
    # Fixed affine rows on [p, prev, ramp, start_limit, stop_limit]:
    # [1,-1,-1,0,0],[-1,1,-1,0,0],[1,0,0,-1,0],[0,1,0,0,-1].
    # Each row has zero bias. Activation > 0 reports the physical violation.
    r,ts,td=pars
    if new and old:return max(0.,max(0.,p-prev-r)+max(0.,prev-p-r))
    if new:return max(0.,p-ts)
    if old:return max(0.,prev-td)
    return 0.

@njit(cache=True)
def decode(logits,cap,avg,x,s,k,dt,physics_only):
    p=np.zeros((H,W));u=np.zeros((H,W),np.bool_);d=np.zeros((H,W))
    avail=np.zeros((H,W),np.bool_)
    pars=np.array([s[k,m.TR],s[k,m.TS],s[k,m.TD]])
    for h in range(H):
        t=x[m.T,k,h];on=x[m.U,k,h]>.5
        p[h,0]=t;u[h,0]=on;avail[h,0]=True
        if not on:continue
        # The finite feasible continuous grid is the common representation.
        mx=max(0.,min(cap[h],t-s[k,m.TM]))
        for z in range(1,W-1):
            if mx<=m.EPS:break
            d[h,z]=mx*z/(W-2);p[h,z]=t-d[h,z]
            u[h,z]=True;avail[h,z]=True
        if max(0.,t-cap[h])<=m.EPS:
            d[h,W-1]=t;avail[h,W-1]=True
    # Carry exactly Boolean physical viability, never the teacher's costs.
    viable=np.zeros((H,W),np.bool_)
    viable[-1]=avail[-1]
    for h in range(H-2,-1,-1):
        for i in range(W):
            if not avail[h,i]:continue
            for j in range(W):
                if viable[h+1,j] and relu_cost(p[h+1,j],p[h,i],u[h+1,j],u[h,i],pars)<=m.EPS:
                    viable[h,i]=True;break
    path=np.zeros(H,np.int64);pv=s[k,m.TP];uv=s[k,m.TU]>.5
    for h in range(H):
        score=-np.inf;label=-1
        for z in range(W):
            if not viable[h,z] or relu_cost(p[h,z],pv,u[h,z],uv,pars)>m.EPS:continue
            if physics_only:
                value=d[h,z]*avg[h]*dt-s[k,m.TK]*(u[h,z] and not uv)
            else:
                value=logits[h,z]
            if value>score:
                label=z;score=value
        if label<0:return np.zeros(H,np.int64)
        path[h]=label;pv=p[h,label];uv=u[h,label]
    return path

def plan(c,p,paths,net,arm):
    x=p[2].copy();f=p[4].copy()
    cand=student.candidates(c,x,f,paths,BUDGET)
    g=0.;accept=proposed=reject=0
    for k,r in cand:
        offers,cap,avg,z=student.describe(c,x,f,k,r,2)
        if arm=="fixedonly":
            pred=np.zeros((H,W),np.float32)
        else:
            with torch.inference_mode():pred=net(torch.from_numpy(z[None]))[0].numpy()
        idx=decode(pred,cap,avg,x,c.st,k,c.costs[0],arm=="fixedonly")
        if not np.any(idx):continue
        proposed+=1
        good,d,u,v,gross=student.validate_indices(x,c.st,k,cap,avg,idx,c.costs[0])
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
    for k in ("checkpoint","student","cohort","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    saved=torch.load(opt.student,weights_only=True);assert saved["meta"]["mode"]==2
    new=student.network();new.load_state_dict(saved["weights"]);new.eval()
    cases=json.loads(opt.cohort.read_bytes())["test"]
    protocol=opt.out/"protocol.json"
    frozen=json.dumps(dict(ids=[it["scenario_id"] for it in cases],
                           student=hashlib.sha256(opt.student.read_bytes()).hexdigest(),
                           code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if protocol.exists():assert protocol.read_text()==frozen
    else:protocol.write_text(frozen)
    rows=[];arms=("base","teacher","student","fixedonly","combined")
    for i,it in enumerate(cases):
        dst=opt.out/(it["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};times={arm:[] for arm in arms}
            for repeat in range(3):
                j=(i+repeat)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter()
                    data,c,p,*_=m.build(net,recipes,rank,ck,dict(file=it["path"],uuid=it["scenario_id"]),[],m.CAP)
                    p=m.finish(c,p);p,_=m.apply_bounded(c,p,[0.,100.,500.,2000.])
                    paths=m.prepare(c,14)
                    p,_=m.run(c,p,"fill",paths,BUDGET)
                    if arm=="base":zz,info=p,dict(checks=0,accepted=0)
                    elif arm=="teacher":zz,info=m.mixed(c,p,"surplus",paths,BUDGET)
                    elif arm=="student":zz,info=student.student_plan(c,p,paths,new,2,False)
                    else:zz,info=plan(c,p,paths,new,arm)
                    assert np.array_equal(zz[2][m.SL],p[2][m.SL])
                    measures=m.a.verify(data,c,zz)
                    times[arm].append(perf_counter()-t)
                    row[arm]=dict(measures,**info)
            for k,tm in times.items():row[k]["seconds"]=median(tm[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print("test",i+1,[(round(row[k]["eur"]-row["base"]["eur"]),row[k]["accepted"],row[k].get("rejected")) for k in arms],flush=True)
    rep={"n":len(rows)}
    for arm,base in (("teacher","base"),("student","teacher"),("fixedonly","teacher"),
                     ("combined","teacher"),("combined","student"),("combined","fixedonly"),("combined","base")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","accepted"):
            v=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()