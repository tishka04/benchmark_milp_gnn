"""Distill spatial spill recut into sink-hour proposals, with a shared feasible decoder."""
from .benchmark_native_spill_recut import (
    get_models,torch,np,get_ctl,delay,prepare,sub,T,U,TF,TM,build_uc_model,
    O,SO,SW,WI,WW,SL,V,HQ,room_path,send_path,ROOT,metrics,audit_physical,
    recut,njit,perf_counter,Path,argparse,json,
)
from torch import nn
import logging

EPS=1.e-8
BUDGET=512
ARMS=("teacher","phys","distill","learned_rank","programmed","programmed_only")

@njit(cache=True)
def snapshot(q,f,rr,ix):
    n,h=q[O].shape
    feat=np.zeros((n*h,8)); upper=np.zeros(n*h)
    for k in range(n):
        for t in range(h):
            i=k*h+t
            need=q[WI,k,t]+q[SO,k,t]
            if need<=EPS: continue
            total=best=first=count=0.
            for ri in ix[k]:
                if ri<0: break
                r=rr[ri]; j=int(r[0,0])
                if j==k or q[O,j,t]<=EPS: continue
                cap=max(0.,min(q[O,j,t],room_path(f,r,t)))
                if cap<=EPS: continue
                if count==0.: first=cap
                count+=1.;total+=cap;best=max(best,cap)
            upper[i]=min(need,total)
            feat[i]=need,total,best,first,count,q[O,k,t],q[WI,k,t],float(t)
    return feat,upper

@njit(cache=True)
def exact_min(a,b):
    # One hidden ReLU layer: W=((1,0),(1,-1)), no bias; output weights (1,-1).
    return max(0.,a)-max(0.,a-b)

@njit(cache=True)
def execute(q,f,rr,ix,order,qty,program):
    h=q.shape[2]; ret=0.
    for i in order:
        k,t=i//h,i%h
        need=q[WI,k,t]+q[SO,k,t]
        left=qty[i]
        for ri in ix[k]:
            if ri<0 or left<=EPS or need<=EPS: break
            r=rr[ri]; j=int(r[0,0])
            if j==k or q[O,j,t]<=EPS: continue
            room=max(0.,room_path(f,r,t))
            cap=min(left,need)
            if program: x=exact_min(exact_min(exact_min(left,need),q[O,j,t]),room)
            else: x=min(cap,q[O,j,t],room)
            if x<=EPS: continue
            w=min(x,q[WI,k,t]); s=x-w
            q[O,j,t]-=x;q[WI,k,t]-=w;q[SO,k,t]-=s;q[WW,k,t]+=w;q[SW,k,t]+=s
            send_path(f,r,t,x)
            left-=x;need-=x;ret+=x
    return ret

def static(net,recipes,r):
    d,c,b,rr,ix=get_ctl(net,recipes,r)
    assert c.costs[0]==1.
    q,f,g,*_=delay(b[2],b[4],c.st,c.costs,rr,ix,False)
    rr,ix=prepare(c,14)
    score=(np.maximum(0.,q[T]-q[U]*c.st[:,TM,None])*c.st[:,TF,None]).ravel()
    order=np.argsort(-score,kind="stable")
    diff,*_=sub(q,f,c.st,c.costs,rr,ix,order[score[order]>EPS],1)
    return d,c,(b[0]-g+diff,b[1],q,b[3],f,b[5]),rr,ix

def model():
    return nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))

def train(pool,net,recipes):
    xs=[];ys=[];lens=[];outside=[]
    for r in pool:
        _,c,b,rr,ix=static(net,recipes,r)
        if c.costs[6]<=c.costs[4]: continue
        q,f=b[2].copy(),b[4].copy()
        recut(q,f,rr,ix,False)
        feat,up=snapshot(q,f,rr,ix)
        before=(q[WI]+q[SO]).ravel()
        recut(q,f,rr,ix,True)
        moved=np.maximum(0.,before-(q[WI]+q[SO]).ravel())
        ok=up>EPS
        xs.append(np.log1p(feat[ok]));lens.append(int(ok.sum()))
        ys.append(np.column_stack((np.log1p(moved[ok]),np.minimum(1.,moved[ok]/up[ok]))))
        outside.append(float(moved[~ok].sum()))
        print("train cases",len(xs),"rows",lens[-1],"teacher outside static support",round(outside[-1]),flush=True)
    x=torch.tensor(np.concatenate(xs),dtype=torch.float32)
    y=torch.tensor(np.concatenate(ys),dtype=torch.float32)
    mean=x.mean(0);std=x.std(0).clamp_min(.05);x=(x-mean)/std
    student=model();opt=torch.optim.AdamW(student.parameters(),lr=.002)
    for _ in range(24):
        for ii in torch.randperm(len(x)).split(1024):
            pred=student(x[ii]);t=y[ii]
            loss=nn.functional.smooth_l1_loss(pred[:,0],t[:,0])+3*nn.functional.smooth_l1_loss(pred[:,1].sigmoid(),t[:,1])
            opt.zero_grad(); loss.backward();opt.step()
    return student.eval(),mean,std,dict(scenarios=len(xs),rows=sum(lens),teacher_outside_static_support_mwh=sum(outside))

@torch.inference_mode()
def run_arm(name,c,b,rr,ix,student,mean,std):
    q,f=b[2].copy(),b[4].copy()
    if c.costs[6]<=c.costs[4]: return q,f,0.
    if name=="teacher": return q,f,recut(q,f,rr,ix,True)
    total=recut(q,f,rr,ix,False)
    feat,up=snapshot(q,f,rr,ix)
    ok=np.flatnonzero(up>EPS)
    if name in ("phys","programmed_only"):
        score=up;qty=up
    else:
        enc=torch.tensor(np.log1p(feat[ok]),dtype=torch.float32)
        pr=student((enc-mean)/std)
        score=np.zeros_like(up);score[ok]=pr[:,0].numpy()
        qty=up.copy()
        if name in ("distill","programmed"):
            qty[ok]*=pr[:,1].sigmoid().numpy()
    order=ok[np.argsort(-score[ok],kind="stable")[:BUDGET]]
    total+=execute(q,f,rr,ix,order,qty,name in ("programmed","programmed_only"))
    return q,f,total

def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--out",type=Path,required=True)
    pa.add_argument("--checkpoint",type=Path)
    pa.add_argument("--cohort",type=Path,default=ROOT/"native_ramp_v1/cohort.json")
    a=pa.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.manual_seed(617);torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    pool=json.loads((ROOT/"native_ramp_v1/cohort.json").read_bytes())
    net,recipes=get_models()
    ck=a.checkpoint or a.out/"checkpoint.pt"
    if ck.exists():
        s=torch.load(ck,weights_only=True);student=model().eval();student.load_state_dict(s["state"])
        mean,std,training=s["mean"],s["std"],s["training"]
    else:
        student,mean,std,training=train(pool["dev"],net,recipes)
        torch.save(dict(state=student.state_dict(),mean=mean,std=std,training=training),ck)
    rows=[]
    for i,r in enumerate(json.loads(a.cohort.read_bytes())["test"]):
        dst=a.out/(r["scenario_id"]+".json")
        if dst.exists(): rows.append(json.loads(dst.read_bytes()));continue
        t=perf_counter();d,c,b,rr,ix=static(net,recipes,r); setup=perf_counter()-t
        rec=dict(r,base=metrics(c,b,0.),base_one_pass_seconds=setup)
        m=build_uc_model(d); outputs={}
        for name in (ARMS if i%2==0 else ARMS[::-1]):
            ts=[]
            for _ in range(4):
                t=perf_counter();q,f,amount=run_arm(name,c,b,rr,ix,student,mean,std);ts.append(perf_counter()-t)
            assert np.array_equal(q[[T,U,V,HQ,SL]],b[2][[T,U,V,HQ,SL]])
            plan=(b[0]-(c.costs[6]-c.costs[4])*amount,b[1],q,b[3],f,b[5])
            rec[name]=dict(metrics(c,plan,float(np.median(ts[1:]))),mwh=amount,audit=audit_physical(d,plan,model=m))
            outputs[name]=(q,f)
        rec["max_programmed_error"]=max(float(np.max(np.abs(a-b))) for u,v in
            (("distill","programmed"),("phys","programmed_only")) for a,b in zip(outputs[u],outputs[v]))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec);print("eval cases",len(rows),[(x,round(rec[x]["mwh"])) for x in ARMS],flush=True)
    report=dict(n=len(rows),budget=BUDGET,training=training,max_audit=max(r[a]["audit"] for r in rows for a in ARMS),
                max_programmed_error=max(r["max_programmed_error"] for r in rows))
    for n,b in ([(a,"base") for a in ARMS]+[(a,"phys") for a in ("distill","learned_rank","teacher","programmed_only")]+[("programmed","distill")]):
        report[n+"_"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            x=np.array([r[n][k]-r[b][k] for r in rows])
            report[n+"_"+b][k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),wins=int(np.sum(x< -1.e-6)))
    (a.out/"summary.json").write_text(json.dumps(report,indent=2));print(report,flush=True)

if __name__=="__main__": main()

