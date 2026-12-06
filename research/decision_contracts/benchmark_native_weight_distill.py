"""Distill the deterministic final redispatch. No LP/MILP calls or labels."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from torch import nn
from . import benchmark_native_weight_order as w
from . import benchmark_native_fixed_substitution as r
from . import benchmark_native_commit_prune as p
from .benchmark_native_weight_programmed import execute
from .benchmark_native_decoder import as_plan
from .benchmark_low_transfer import evaluate
from src.milp.model import build_uc_model

@njit(cache=True)
def inputs(q,f,st,routes,ix):
    n,h=q[r.T].shape
    x=np.zeros((n,h,13))
    bound=np.zeros((n,h,4))
    for k in range(n):
        for t in range(h):
            local=q[r.O,k,t]+q[r.WW,k,t]+q[r.SW,k,t]
            down=r.down_room(q,st,k,t,t+1)
            bound[k,t,0]=down
            bound[k,t,1]=max(0.,q[r.O,k,t])
            bound[k,t,2]=max(0.,q[r.WW,k,t])
            bound[k,t,3]=max(0.,q[r.SW,k,t])
            x[k,t,0]=down; x[k,t,1]=q[r.T,k,t]
            x[k,t,2]=st[k,r.TF]/100.
            x[k,t,3]=q[r.O,k,t];x[k,t,4]=q[r.WW,k,t];x[k,t,5]=q[r.SW,k,t]
            room,export,spills,count=0.,0.,0.,0.
            for ri in ix[k]:
                if ri<0:break
                rr=routes[ri]; j=int(rr[0,0])
                room+=min(max(0.,r.room_path(f,rr,t)),max(0.,q[r.O,j,t]+q[r.WW,j,t]+q[r.SW,j,t]))
                back=1.e12
                for l,sg,cap in rr[1:]:
                    if l<0:break
                    back=min(back,cap+sg*f[int(l),t])
                export+=min(max(0.,back),r.down_room(q,st,j,t,t+1))
                spills+=q[r.O,j,t]+q[r.WW,j,t]+q[r.SW,j,t]
                count+=1.
            x[k,t,6]=room;x[k,t,7]=export;x[k,t,8]=spills
            x[k,t,9]=count;x[k,t,10]=min(down,room);x[k,t,11]=min(local,export)
            x[k,t,12]=t/h
    return np.log1p(np.maximum(0.,x)).astype(np.float32),bound

@njit(cache=True)
def treeflow(inj,topo,f):
    accum=inj.copy()
    delta=np.zeros_like(f)
    for ni in range(len(topo)):
        k,pa,l,sg,_=topo[ni]
        k,pa,l=int(k),int(pa),int(l)
        if l>=0:
            delta[l]=sg*accum[k]
            accum[pa]+=accum[k]
    return delta

def output(c,start,pred,guard):
    d=np.moveaxis(pred,2,0).copy()
    f0=start[4]
    def injection():return d[1]+d[2]+d[3]-d[0]
    if guard:
        total0=d[0].sum(axis=0)
        total1=d[1:].sum(axis=(0,1))
        m=np.minimum(total0,total1)
        d[0]*=np.divide(m,total0,out=np.zeros_like(m),where=total0>0)
        d[1:]*=np.divide(m,total1,out=np.zeros_like(m),where=total1>0)
    fd=treeflow(injection(),c.topology,f0)
    if guard:
        ed=c.topology[c.topology[:,2]>=0]
        caps=np.zeros(len(ed));caps[ed[:,2].astype(int)]=ed[:,4]
        head=np.maximum(0.,caps[:,None]-np.sign(fd)*f0)
        ratio=np.divide(head,np.abs(fd),out=np.ones_like(fd),where=np.abs(fd)>1.e-10)
        frac=np.minimum(1.,ratio.min(axis=0,initial=1.))
        d*=frac
        fd*=frac
    q=start[2].copy()
    for ch,dd in zip((r.T,r.O,r.WW,r.SW),d,strict=True):q[ch]-=dd
    q[r.WI]+=d[2];q[r.SO]+=d[3]
    reduction=float((c.st[:,r.TF,None]*d[0]+c.costs[6]*d[1]+c.costs[4]*(d[2]+d[3])).sum())
    return start[0]-reduction,start[1],q,start[3],f0+fd,start[5]

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True)
    opt=a.parse_args();opt.out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(209);torch.set_num_threads(1)
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads((p.ROOT/"native_ramp_v1/cohort.json").read_bytes())
    assert not {x["scenario_id"] for x in pool["dev"]}&{x["scenario_id"] for x in pool["test"]}
    sel=[r.T,r.O,r.WW,r.SW]
    xx,bb,yy=[],[],[]
    for i,row in enumerate(pool["dev"]):
        dest=opt.out/(row["scenario_id"]+".npz")
        if not dest.exists():
            _,c,plan,rr,ix,order=w.pipeline(net,recipes,row)
            x,b=inputs(plan[2],plan[4],c.st,rr,ix)
            _,orders=w.menus(c,plan,rr,ix,order)
            teacher,_=execute(r.move,c,plan,rr,ix,orders[3])
            y=np.moveaxis(plan[2][sel]-teacher[2][sel],0,-1).clip(0)
            np.savez_compressed(dest,x=x,b=b,y=y)
        with np.load(dest) as z:
            xx.append(z["x"].reshape(-1,13)); bb.append(z["b"].reshape(-1,4)); yy.append(z["y"].reshape(-1,4))
        print("train data",i+1,flush=True)
    X=torch.tensor(np.concatenate(xx));B=torch.tensor(np.concatenate(bb),dtype=torch.float32)
    Y=torch.tensor(np.concatenate(yy),dtype=torch.float32)
    m=X.mean(0);s=X.std(0).clamp(min=.1)
    X=(X-m)/s
    student=nn.Sequential(nn.Linear(13,40),nn.SiLU(),nn.Linear(40,24),nn.SiLU(),nn.Linear(24,4),nn.Sigmoid())
    optimizer=torch.optim.AdamW(student.parameters(),lr=.004)
    for ep in range(70):
        for ids in torch.randperm(len(X)).split(1024):
            optimizer.zero_grad()
            d=student(X[ids])*B[ids]
            loss=(nn.functional.smooth_l1_loss(torch.log1p(d),torch.log1p(Y[ids]),reduction="none")*
                  torch.where(Y[ids]>1.e-6,2.,1.)).mean()
            loss.backward();optimizer.step()
    student.eval()
    torch.save(dict(state=student.state_dict(),mean=m,std=s),opt.out/"student.pt")
    rows=[]
    for i,row in enumerate(pool["test"]):
        dest=opt.out/("dev_"+row["scenario_id"]+".json")
        if not dest.exists():
            d,c,plan,rr,ix,order=w.pipeline(net,recipes,row)
            t=perf_counter();_,orders=w.menus(c,plan,rr,ix,order)
            teacher,_=execute(r.move,c,plan,rr,ix,orders[3])
            teach_ms=1000*(perf_counter()-t)
            t=perf_counter();x,b=inputs(plan[2],plan[4],c.st,rr,ix)
            with torch.no_grad():pred=student((torch.from_numpy(x)-m)/s).numpy().astype(float)*b
            prep=perf_counter()-t
            t=perf_counter();raw=output(c,plan,pred,False);rawtime=prep+perf_counter()-t
            t=perf_counter();guard=output(c,plan,pred,True);guardtime=prep+perf_counter()-t
            model=build_uc_model(d)
            raw_a=evaluate(d,as_plan(raw),model=model)
            guard_a=p.audit_physical(d,guard,model=model)
            assert np.array_equal(guard[2][r.SL],plan[2][r.SL])
            rec=dict(id=row["scenario_id"],base=p.metrics(c,plan,0.),teacher=p.metrics(c,teacher,teach_ms/1000),
                raw_violation=raw_a["max_violation"],raw_bad=len(raw_a["infeasibilities"]),raw_ms=1000*rawtime,
                student=p.metrics(c,guard,guardtime),student_audit=guard_a)
            tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dest)
        else:rec=json.loads(dest.read_bytes())
        rows.append(rec);print("dev",i+1,rec["raw_bad"],round(rec["student"]["eur"]-rec["teacher"]["eur"]),flush=True)
    def pair(a,b,k):return [z[a][k]-z[b][k] for z in rows]
    res=dict(n_train=len(pool["dev"]),n_eval=len(rows),raw_feasible=sum(z["raw_bad"]==0 for z in rows),
             raw_worst=max(z["raw_violation"] for z in rows),max_audit=max(z["student_audit"] for z in rows))
    for a,b in (("teacher","base"),("student","base"),("student","teacher")):
        res[a+"_"+b]={k:{"median":float(np.median(pair(a,b,k))),"p90":float(np.quantile(pair(a,b,k),.9))}
                      for k in ("eur","ens","direct_co2_t","seconds")}
    denom=sum(pair("base","teacher","eur"))
    res["fraction_teacher_cost_savings_sum"]=sum(pair("base","student","eur"))/denom if denom else None
    (opt.out/"summary.json").write_text(json.dumps(res,indent=2))
    print(json.dumps(res,indent=2),flush=True)

if __name__=="__main__":main()
