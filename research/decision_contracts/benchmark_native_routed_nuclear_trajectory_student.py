"""Directly imitate shutdown trajectories without the teaching DP at inference."""
import argparse, hashlib, json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch
from torch import nn

from . import benchmark_native_routed_nuclear_commitment_dp as m
from .benchmark_native_routed_nuclear_distill import one

H=24
BUDGET=8

@njit(cache=True)
def matrix(x,f,s,path,k,j):
    z=np.zeros((H,16),np.float32)
    scale=max(s[k,m.TM],np.max(x[m.T,k]),1.)
    for t in range(H):
        p=x[m.T,k,t]
        a=max(0.,s[j,m.NC]-x[m.N,j,t])
        b=max(0.,m.room_path(f,path,t))
        z[t,0]=p/scale
        z[t,1]=x[m.U,k,t]
        z[t,2]=a/scale
        z[t,3]=b/scale
        z[t,4]=(min(a,b)-p)/scale
        z[t,5]=(s[k,m.TD]-(s[k,m.TP] if t==0 else x[m.T,k,t-1]))/scale
        z[t,6]=(s[k,m.TS]-(x[m.T,k,t] if t==H-1 else x[m.T,k,t+1]))/scale
        z[t,7]=x[m.N,j,t]/max(s[j,m.NC],1.)
        z[t,8]=.5*s[j,m.NC]/scale
        z[t,9]=s[k,m.TR]/scale
        z[t,10]=s[k,m.TM]/scale
        z[t,11]=s[k,m.TS]/scale
        z[t,12]=s[k,m.TD]/scale
        z[t,13]=t/(H-1)
        z[t,14]=s[k,m.TU] if t==0 else x[m.U,k,t-1]
        z[t,15]=(s[k,m.TF]-s[j,m.NK])/100.
    return z

@njit(cache=True)
def feasible(x,f,s,path,k,j,mask):
    # Raw proposal receives no optimization: either the full outage is feasible or reject.
    prev=s[k,m.TP]; on0=s[k,m.TU]>.5
    lastextra=0.
    gain=0.; total=0.
    starts=np.zeros(H)
    for t in range(H):
        old=x[m.T,k,t]
        on=x[m.U,k,t]>.5 and not mask[t]
        p=old if on else 0.
        extra=old-p
        if extra > min(s[j,m.NC]-x[m.N,j,t],m.room_path(f,path,t))+m.EPS:
            return False,0.,0.,starts
        if on and on0 and abs(p-prev)>s[k,m.TR]+m.EPS:
            return False,0.,0.,starts
        if on and not on0:
            if p>s[k,m.TS]+m.EPS:return False,0.,0.,starts
            starts[t]=1.
        if not on and on0 and prev>s[k,m.TD]+m.EPS:
            return False,0.,0.,starts
        if t and abs(x[m.N,j,t]+extra-x[m.N,j,t-1]-lastextra)>.5*s[j,m.NC]+m.EPS:
            return False,0.,0.,starts
        prev=p; on0=on; lastextra=extra; total+=extra
    gain=total*(s[k,m.TF]-s[j,m.NK])
    return True,gain,total,starts

def network():
    return nn.Sequential(nn.Flatten(),nn.Linear(H*16,96),nn.SiLU(),
                         nn.Linear(96,64),nn.SiLU(),nn.Linear(64,H))

@njit(cache=True)
def gate_relu(z,logit):
    # Fixed affine hidden neurons (1,0) and (1,-1), ReLU, then [1,-1].
    # Inputs are nonnegative nuclear and directional route headroom.
    # An AND with the independently learned shutdown decision stays outside this cell.
    keep=np.zeros(H,np.bool_)
    for t in range(H):
        clipped=max(0.,z[t,2])-max(0.,z[t,2]-z[t,3])
        keep[t]=logit[t]>0 and clipped+2.e-6>=z[t,0] and z[t,1]>.5
    return keep

def direct(c,p,paths,candidates,model,programmed):
    x=p[2].copy(); f=p[4].copy()
    total=0.; accept=0.; proposed=0
    for _,k,ri in candidates:
        path=paths[0][ri];j=int(path[0,0])
        z=matrix(x,f,c.st,path,k,j)
        with torch.inference_mode(): logit=model(torch.from_numpy(z[None]))[0].numpy()
        off=gate_relu(z,logit) if programmed else ((logit>0)&(x[m.U,k]>.5))
        if not np.any(off):continue
        proposed+=1
        good,rate,vol,starts=feasible(x,f,c.st,path,k,j,off)
        gain=rate*c.costs[0]+c.st[k,m.TK]*(x[m.V,k].sum()-starts.sum())
        if not good or gain<=m.EPS or vol<=m.EPS:continue
        transfer=np.where(off,x[m.T,k],0.)
        x[m.T,k]-=transfer; x[m.N,j]+=transfer; x[m.U,k,off]=0.;x[m.V,k]=starts
        for t in np.flatnonzero(transfer>0.):m.send_path(f,path,int(t),transfer[t])
        total+=gain;accept+=1
    return (p[0]-total,p[1],x,p[3],f,p[5]),proposed,accept

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("dev","checkpoint","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--test",type=Path)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(871670);torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    dev=json.loads(opt.dev.read_bytes())["test"]
    dev_ids={it["scenario_id"] for it in dev}
    def prep(it):
        data,c,p,*_=m.build(net,recipes,rank,ck,dict(file=it["path"],uuid=it["scenario_id"]),[],m.CAP)
        p=m.finish(c,p);p,_=m.apply_bounded(c,p,[0.,100.,500.,2000.])
        paths=m.prepare(c,14)
        return data,c,p,paths
    f=opt.out/"student.pt"
    meta={"dev":hashlib.sha256(opt.dev.read_bytes()).hexdigest(),
          "code":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          "checkpoint":hashlib.sha256(opt.checkpoint.read_bytes()).hexdigest()}
    if not f.exists():
        xs=[];ys=[]
        for i,it in enumerate(dev):
            out=opt.out/("train_"+it["scenario_id"]+".npz")
            if not out.exists():
                _,c,p,paths=prep(it)
                cand=sorted(m.priorities(p[2],p[4],c.st,*paths))[:64]
                xx=[];yy=[]
                for _,k,ri in cand:
                    path=paths[0][ri];j=int(path[0,0])
                    gain,amount,cap,mask,start,j,path=one(c,p[2],p[4],paths[0],k,ri)
                    zz=matrix(p[2],p[4],c.st,path,k,j)
                    yy.append(((p[2][m.U,k]>.5)&(mask<.5)) if gain>m.EPS else np.zeros(H,bool))
                    xx.append(zz)
                tmp=out.with_suffix(".tmp")
                with tmp.open("wb") as stream: np.savez(stream,z=np.asarray(xx).reshape(-1,H,16),y=np.asarray(yy).reshape(-1,H))
                tmp.replace(out)
            with np.load(out) as d:
                xs.append(d["z"]);ys.append(d["y"])
            print("dev",i+1,len(xs[-1]),int(np.sum(ys[-1])),flush=True)
        a=torch.tensor(np.concatenate(xs),dtype=torch.float32)
        y=torch.tensor(np.concatenate(ys),dtype=torch.float32)
        student=network();optimizer=torch.optim.AdamW(student.parameters(),lr=.004)
        for _ in range(225):
            optimizer.zero_grad();pred=student(a)
            loss=nn.functional.binary_cross_entropy_with_logits(pred,y,pos_weight=torch.tensor(5.))
            loss.backward();optimizer.step()
        tmp=f.with_suffix(".tmp")
        torch.save(dict(meta=meta,weights=student.state_dict(),n=len(y),positive=int((y>0).sum())),tmp);tmp.replace(f)
    saved=torch.load(f,weights_only=True);assert saved["meta"]==meta
    print("training frozen",saved["n"],saved["positive"],flush=True)
    if not opt.test:
        return
    test=json.loads(opt.test.read_bytes())["test"]
    assert dev_ids.isdisjoint(it["scenario_id"] for it in test)
    protocol=opt.out/"test_protocol.json"
    frozen=json.dumps(dict(ids=[it["scenario_id"] for it in test],student=hashlib.sha256(f.read_bytes()).hexdigest()))
    if protocol.exists():assert protocol.read_text()==frozen
    else:protocol.write_text(frozen)
    student=network();student.load_state_dict(saved["weights"]);student.eval()
    rows=[]; arms=("base","teacher","student","programmed")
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
                    if arm=="base":zz,num,proposed=p,0,0
                    elif arm=="teacher":
                        zz,info=m.run(c,p,"onoff",paths,BUDGET)
                        num,proposed=info["accepted"],info["checks"]
                    else:
                        cand=sorted(m.priorities(p[2],p[4],c.st,*paths))[:BUDGET]
                        zz,proposed,num=direct(c,p,paths,cand,student,arm=="programmed")
                    assert np.array_equal(zz[2][m.SL],p[2][m.SL])
                    measures=m.a.verify(data,c,zz)
                    times[arm].append(perf_counter()-t)
                    row[arm]=dict(measures,proposed=proposed,accepted=num)
            for k,tm in times.items():row[k]["seconds"]=median(tm[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print("test",i+1,[(round(row[k]["eur"]-row["base"]["eur"]),row[k]["accepted"]) for k in arms],flush=True)
    rep={"n":len(rows)}
    for arm,base in (("teacher","base"),("student","teacher"),("programmed","student"),("programmed","teacher"),("programmed","base")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","proposed","accepted"):
            v=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
