"""Distill paired source-target transfers, with exact nodal conservation."""
import argparse,ast,inspect,json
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
from src.milp.model import build_uc_model

BUDGET=256
class Trace(ast.NodeTransformer):
    def visit_AugAssign(self,node):
        if isinstance(node.target,ast.Name) and node.target.id=="accepted":
            q=ast.parse("trace[accepted,0]=k\ntrace[accepted,1]=a\ntrace[accepted,2]=ri\ntrace[accepted,3]=x").body
            return [*(ast.copy_location(t,node) for t in q),node]
        return node

def instrument():
    tree=Trace().visit(ast.parse(inspect.getsource(r.move.py_func)))
    fn=tree.body[0];fn.name="teacher_trace";fn.decorator_list=[]
    fn.args.args.append(ast.arg(arg="trace"))
    g=dict(vars(r))
    exec(compile(ast.fix_missing_locations(tree),__file__,"exec"),g)
    return njit(g["teacher_trace"])
teacher_trace=instrument()

@njit(cache=True)
def apply(q,f,st,cost,routes,actions):
    delta,used,vol=0.,0,0.
    for row in actions:
        k,h,ri,ask=row
        k,h,ri=int(k),int(h),int(ri)
        rr=routes[ri]; j=int(rr[0,0])
        x=min(ask,r.down_room(q,st,k,h,h+1),r.room_path(f,rr,h),q[r.O,j,h]+q[r.WW,j,h]+q[r.SW,j,h])
        if x<=1.e-8:continue
        o=min(x,q[r.O,j,h]);ww=min(x-o,q[r.WW,j,h]);ss=x-o-ww
        val=x*st[k,r.TF]+o*cost[6]+(ww+ss)*cost[4]
        if val<=1.e-8:continue
        q[r.O,j,h]-=o; q[r.WW,j,h]-=ww; q[r.SW,j,h]-=ss
        q[r.WI,j,h]+=ww; q[r.SO,j,h]+=ss; q[r.T,k,h]-=x
        r.send_path(f,rr,h,x)
        delta+=val;used+=1;vol+=x
    return delta,used,vol

def run(c,plan,routes,actions):
    q,f=plan[2].copy(),plan[4].copy()
    d,n,v=apply(q,f,c.st,c.costs,routes,actions)
    return (plan[0]-d,plan[1],q,plan[3],f,plan[5]),dict(used=n,requested=float(actions[:,3].sum()),delivered=v)

@njit(cache=True)
def pairs(q,f,st,cost,routes,ix):
    n,h=q[r.T].shape
    a=np.empty((len(routes)*h,4),dtype=np.float64)
    feat=np.empty((len(a),10),dtype=np.float32)
    vals=np.empty(len(a))
    i=0
    for k in range(n):
        for t in range(h):
            down=r.down_room(q,st,k,t,t+1)
            if down<=1.e-8:continue
            for ri in ix[k]:
                if ri<0:break
                rr=routes[ri]; j=int(rr[0,0])
                over=q[r.O,j,t]; wind=q[r.WW,j,t]; solar=q[r.SW,j,t]
                cap=max(0.,r.room_path(f,rr,t))
                mx=min(down,cap,over+wind+solar)
                if mx<=1.e-8:continue
                o=min(mx,over)
                val=mx*st[k,r.TF]+o*cost[6]+(mx-o)*cost[4]
                if val<=1.e-8:continue
                dist=0.
                for e,_sg,_cap in rr[1:]:
                    if e>=0:dist+=1.
                a[i,0]=k;a[i,1]=t;a[i,2]=ri;a[i,3]=mx
                feat[i,0]=np.log1p(down);feat[i,1]=np.log1p(over)
                feat[i,2]=np.log1p(wind);feat[i,3]=np.log1p(solar)
                feat[i,4]=np.log1p(min(cap,1.e5));feat[i,5]=dist
                feat[i,6]=t/h;feat[i,7]=np.log1p(mx);feat[i,8]=st[k,r.TF]/100.
                feat[i,9]=np.log1p(val)/10.
                vals[i]=val
                i+=1
    return a[:i],feat[:i],vals[:i]

def data(c,plan,routes,ix,order):
    _,orders=w.menus(c,plan,routes,ix,order)
    t0=perf_counter();teacher,_=execute(r.move,c,plan,routes,ix,orders[3]); elapsed=perf_counter()-t0
    trace=np.empty((len(routes)*plan[2].shape[2],4))
    q,f=plan[2].copy(),plan[4].copy()
    _,n,_,_=teacher_trace(q,f,c.st,c.costs,routes,ix,orders[3],1,trace)
    trace=trace[:n]
    rebuilt,_=run(c,plan,routes,trace)
    for i,(l,k) in enumerate(zip(teacher,rebuilt,strict=True)):
        np.testing.assert_allclose(l,k,atol=1.e-5 if i==0 else 1.e-8,rtol=0.)
    return teacher,trace,elapsed

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True)
    opt=a.parse_args();opt.out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(267);torch.set_num_threads(1)
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads((p.ROOT/"native_ramp_v1/cohort.json").read_bytes())
    assert not {x["scenario_id"] for x in pool["dev"]}&{x["scenario_id"] for x in pool["test"]}
    xx,yy=[],[]
    totals=covered=0.
    for i,row in enumerate(pool["dev"]):
        dest=opt.out/(row["scenario_id"]+".npz")
        if not dest.exists():
            _,c,plan,rr,ix,order=w.pipeline(net,recipes,row)
            teacher,trace,_=data(c,plan,rr,ix,order)
            act,x,_=pairs(plan[2],plan[4],c.st,c.costs,rr,ix)
            quantities={tuple(t[:3]):t[3] for t in trace}
            val=np.array([quantities.get(tuple(a[:3]),0.) for a in act])
            y=np.minimum(1.,val/act[:,3])
            np.savez_compressed(dest,x=x,y=y,total=trace[:,3].sum(),covered=np.minimum(val,act[:,3]).sum())
        with np.load(dest) as z:
            xx.append(z["x"]);yy.append(z["y"]);totals+=float(z["total"]);covered+=float(z["covered"])
        print("train data",i+1,flush=True)
    X=torch.tensor(np.concatenate(xx)); Y=torch.tensor(np.concatenate(yy),dtype=torch.float32)
    m,s=X.mean(0),X.std(0).clamp(min=.1);X=(X-m)/s
    student=nn.Sequential(nn.Linear(10,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
    optm=torch.optim.AdamW(student.parameters(),lr=.004)
    for e in range(60):
        for ids in torch.randperm(len(X)).split(1024):
            optm.zero_grad()
            logits=student(X[ids]).squeeze(1)
            loss=(nn.functional.binary_cross_entropy_with_logits(logits,Y[ids],reduction="none")*
                  torch.where(Y[ids]>1.e-6,5.,1.)).mean()
            loss.backward();optm.step()
    student.eval()
    torch.save(dict(state=student.state_dict(),mean=m,std=s),opt.out/"student.pt")
    rows=[]
    for i,row in enumerate(pool["test"]):
        dest=opt.out/("dev_"+row["scenario_id"]+".json")
        if not dest.exists():
            d,c,plan,rr,ix,order=w.pipeline(net,recipes,row)
            teacher,trace,_=data(c,plan,rr,ix,order)
            start=perf_counter();_,orders=w.menus(c,plan,rr,ix,order)
            _=execute(r.move,c,plan,rr,ix,orders[3])
            teacher_time=perf_counter()-start
            start=perf_counter();act,x,vals=pairs(plan[2],plan[4],c.st,c.costs,rr,ix)
            prep=perf_counter()-start
            stats={}
            mod=build_uc_model(d)
            for name in (("fixed","learn","orderonly") if i%2==0 else ("orderonly","learn","fixed")):
                start=perf_counter()
                if name=="fixed": priority=vals
                else:
                    with torch.no_grad(): fraction=torch.sigmoid(student((torch.from_numpy(x)-m)/s).squeeze(1)).numpy()
                    priority=vals*fraction
                best=np.argsort(-priority,kind="stable")[:BUDGET]
                selected=act[best].copy()
                if name=="learn":selected[:,3]*=fraction[best]
                q,info=run(c,plan,rr,selected)
                elapsed=prep+perf_counter()-start
                assert np.array_equal(q[2][r.SL],plan[2][r.SL])
                stats[name]=dict(p.metrics(c,q,elapsed),**info,audit=p.audit_physical(d,q,model=mod))
            rec=dict(id=row["scenario_id"],n_pairs=len(act),teacher_actions=len(trace),base=p.metrics(c,plan,0),
                     teacher=dict(p.metrics(c,teacher,teacher_time),audit=p.audit_physical(d,teacher,model=mod)),**stats)
            tmp=dest.with_suffix(".tmp"); tmp.write_text(json.dumps(rec)); tmp.replace(dest)
        else:rec=json.loads(dest.read_bytes())
        rows.append(rec);print("dev",i+1,[round(rec[k]["eur"]-rec["teacher"]["eur"]) for k in ("fixed","learn","orderonly")],flush=True)
    res=dict(n_train=len(pool["dev"]),n_eval=len(rows),training_teacher_volume_coverage=covered/totals)
    for u,v in (("teacher","base"),("fixed","teacher"),("learn","teacher"),("orderonly","teacher"),
                ("learn","fixed"),("orderonly","fixed")):
        ss={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            aa=np.array([z[u][k]-z[v][k] for z in (rows[1:] if k=="seconds" else rows)])
            ss[k]=dict(median=float(np.median(aa)),p90=float(np.quantile(aa,.9)),wins=int(np.sum(aa<-1.e-6)),
                ties=int(np.sum(np.abs(aa)<=1.e-6)))
        res[u+"_"+v]=ss
    res["max_audit"]=max(z[k]["audit"] for z in rows for k in ("teacher","fixed","learn","orderonly"))
    res["saved_fraction"]={u:sum(z["base"]["eur"]-z[u]["eur"] for z in rows)/
        sum(z["base"]["eur"]-z["teacher"]["eur"] for z in rows) for u in ("fixed","learn","orderonly")}
    (opt.out/"summary.json").write_text(json.dumps(res,indent=2))
    print(json.dumps(res,indent=2),flush=True)

if __name__=="__main__":main()
