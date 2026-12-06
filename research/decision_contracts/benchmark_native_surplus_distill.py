"""Distill residual ten-edge redispatch into target-hour MW proposals."""
from .benchmark_native_residual_long_surplus import (
    p, np, torch, nn, get_ctl, prepare, delay, json, argparse, Path, logging,
    perf_counter, build_uc_model, metrics, T, U, V, SL, HQ, TF, TM, sub,
)
from .benchmark_native_fixed_substitution import (
    O, WW, SW, WI, SO, down_room, room_path, send_path, BUDGET, njit,
)

@njit(cache=True)
def bounded(q,f,st,cost,r,ix,order,width,qty):
    delta,accepted,mwh=0.,0,0.
    htotal=q.shape[2]
    targets=0
    for idx in order:
        k,a=idx//htotal,idx%htotal
        b=a+width
        if b>htotal or down_room(q,st,k,a,b)<=1.e-8:
            continue
        targets+=1
        left=qty[idx]
        for ri in ix[k]:
            if ri<0:break
            rr=r[ri]
            j=int(rr[0,0])
            x=min(left,down_room(q,st,k,a,b))
            if x<=1.e-8: break
            for h in range(a,b):
                x=min(x,q[O,j,h]+q[WW,j,h]+q[SW,j,h],room_path(f,rr,h))
            if x<=1.e-8: continue
            d=-st[k,TF]*x*width
            for h in range(a,b):
                o=min(x,q[O,j,h]); w=min(x-o,q[WW,j,h]); s=x-o-w
                d-=o*cost[6]+(w+s)*cost[4]
            if d>=-1.e-8: continue
            for h in range(a,b):
                o=min(x,q[O,j,h]); w=min(x-o,q[WW,j,h]); s=x-o-w
                q[O,j,h]-=o; q[WW,j,h]-=w; q[SW,j,h]-=s
                q[WI,j,h]+=w; q[SO,j,h]+=s
                q[T,k,h]-=x
                send_path(f,rr,h,x)
            left-=x
            accepted+=1
            delta+=d
            mwh+=x*width
        if targets>=BUDGET:
            break
    return delta,accepted,targets,mwh

@njit(cache=True)
def feature_data(q,f,st,edge):
    n,h=q[T].shape
    src=np.maximum(0.,q[O]+q[WW]+q[SW])
    ea=edge[:,0].astype(np.int64); eb=edge[:,1].astype(np.int64)
    fac=np.empty((len(edge),h)); bac=np.empty_like(fac)
    parent=np.full(n,-1,np.int64); pe=np.full(n,-1,np.int64)
    sg=np.zeros(n,np.int64); order=np.zeros(n,np.int64)
    parent[0]=0
    size=1
    for i in range(n):
        assert i<size, "not a connected tree"
        k=order[i]
        for e in range(len(edge)):
            if ea[e]==k:j=eb[e]; sign=1
            elif eb[e]==k:j=ea[e]; sign=-1
            else:continue
            if parent[j]<0:
                parent[j]=k; pe[j]=e; sg[j]=sign
                order[size]=j; size+=1
    for e in range(len(edge)):
        l=int(edge[e,2]); s=edge[e,3]; cp=edge[e,4]
        fac[e]=np.maximum(0.,cp-s*f[l]); bac[e]=np.maximum(0.,cp+s*f[l])
    fw=np.zeros_like(fac); bw=np.zeros_like(bac)
    caps=np.empty((4,n,h))
    for step in range(11):
        tot=src.copy()
        for e in range(len(edge)):
            tot[ea[e]]+=bw[e]; tot[eb[e]]+=fw[e]
        if step==4:caps[0]=tot
        if step==6:caps[1]=tot
        if step==10:
            caps[2]=tot
            break
        for e in range(len(edge)):
            old=fw[e].copy()
            fw[e]=np.minimum(fac[e],np.maximum(0.,tot[ea[e]]-bw[e]))
            bw[e]=np.minimum(bac[e],np.maximum(0.,tot[eb[e]]-old))
    tot=src.copy(); to_par=np.zeros_like(src)
    for i in range(n-1,0,-1):
        k=order[i]; pa=parent[k]; e=pe[k]
        cap=bac[e] if sg[k]==1 else fac[e]
        to_par[k]=np.minimum(cap,tot[k])
        tot[pa]+=to_par[k]
    for i in range(1,n):
        k=order[i]; pa=parent[k]; e=pe[k]
        cap=fac[e] if sg[k]==1 else bac[e]
        tot[k]+=np.minimum(cap,np.maximum(0.,tot[pa]-to_par[k]))
    caps[3]=tot
    head=np.empty_like(src)
    for j in range(n):
        for t in range(h):head[j,t]=down_room(q,st,j,t,t+1)
    return head,caps

def features(c,q,f):
    edge=np.ascontiguousarray(c.topology[c.topology[:,2]>=0])
    assert len(edge)==len(c.st)-1
    head,caps=feature_data(q,f,c.st,edge)
    assert np.all(caps[2]<=caps[3]+1.e-7)
    mw=np.minimum(head,caps[2]); co=c.st[:,TF,None]+np.zeros_like(head)
    x=np.stack((head,caps[0],caps[1],caps[2],q[O]+q[WW]+q[SW],
                q[T],co,np.broadcast_to(np.arange(head.shape[1]),head.shape)),axis=-1).reshape(-1,8)
    return np.log1p(np.maximum(x,0.)).astype(np.float32),mw.ravel(),co.ravel(),head,caps

def state(net,recipes,r):
    d,c,b,rr,ix=get_ctl(net,recipes,r)
    q,f,g,_,_=delay(b[2],b[4],c.st,c.costs,rr,ix,False)
    return d,c,(b[0]-g,b[1],q,b[3],f,b[5])

def ref(c,b,rr,ix):
    q,f=b[2].copy(),b[4].copy()
    score=(np.maximum(0.,q[T]-q[U]*c.st[:,TM,None])*c.st[:,TF,None]).ravel()
    order=np.argsort(-score,kind="stable");order=order[score[order]>1.e-8]
    d,n,budget,_=sub(q,f,c.st,c.costs,rr,ix,order,1)
    return q,f,d,n,budget

def model():
    return nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True)
    opt=a.parse_args();opt.out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(474);torch.set_num_threads(1);logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads((p.ROOT/"native_ramp_v1/cohort.json").read_bytes())
    X=[];Y=[]; n_eligible=n_extra=0;cap_sum=extra_sum=covered=total=0.
    for i,r in enumerate(pool["dev"]):
        _,c,b=state(net,recipes,r)
        rr,ix=prepare(c,10);q,f,d,n,budget=ref(c,b,rr,ix)
        x,mw,co,head,caps=features(c,b[2],b[4])
        diff=np.minimum(head,caps[3])-np.minimum(head,caps[2])
        n_eligible+=int((head>1.e-8).sum()); n_extra+=int((diff>1.e-8).sum())
        cap_sum+=float(mw.sum());extra_sum+=float(diff.sum())
        y=np.maximum(0.,b[2][T]-q[T]).ravel()
        covered+=float(np.minimum(y,mw).sum());total+=float(y.sum())
        y=np.minimum(y,mw)
        active=np.flatnonzero(mw>1.e-8)
        X.append(x[active]);Y.append(y[active].astype(np.float32))
        print("train",i+1,len(active),int((y>1.e-8).sum()),flush=True)
    x=torch.from_numpy(np.concatenate(X));y=torch.from_numpy(np.concatenate(Y))
    mu=x.mean(0);sd=x.std(0).clamp(min=.1);x=(x-mu)/sd
    mod=model(); optm=torch.optim.AdamW(mod.parameters(),lr=.004)
    for epoch in range(30):
        for j in torch.randperm(len(y)).split(512):
            z=mod(x[j]); yy=y[j]; positive=yy>1.e-8
            loss=nn.functional.binary_cross_entropy_with_logits(z[:,0],positive.float())
            if positive.any():loss=loss+nn.functional.smooth_l1_loss(z[positive,1],torch.log1p(yy[positive]))
            optm.zero_grad();loss.backward();optm.step()
    mod.eval()
    torch.save(dict(state=mod.state_dict(),mean=mu,std=sd),opt.out/"model.pt")
    rows=[]
    for i,r in enumerate(pool["test"]):
        dest=opt.out/(r["scenario_id"]+".json")
        d,c,b=state(net,recipes,r);m=build_uc_model(d)
        arms={}
        for name in (("fixed","learn","teacher") if i%2==0 else ("teacher","learn","fixed")):
            ts=[]
            for _ in range(3):
                t=perf_counter();rr,ix=prepare(c,10)
                if name=="teacher":q,f,delta,n,budget=ref(c,b,rr,ix)
                else:
                    x,mw,co,head,caps=features(c,b[2],b[4])
                    if name=="learn":
                        with torch.no_grad():zz=mod((torch.from_numpy(x)-mu)/sd)
                        qty=np.minimum(mw,np.expm1(np.clip(zz[:,1].numpy(),0,14)))
                        score=qty*torch.sigmoid(zz[:,0]).numpy()*co
                    else:qty=mw;score=qty*co
                    order=np.argsort(-score,kind="stable");order=order[score[order]>1.e-8]
                    q,f=b[2].copy(),b[4].copy()
                    delta,n,budget,_=bounded(q,f,c.st,c.costs,rr,ix,order,1,qty)
                ts.append(perf_counter()-t)
            assert np.array_equal(q[[SL,U,V,HQ]],b[2][[SL,U,V,HQ]])
            pp=(b[0]+delta,b[1],q,b[3],f,b[5])
            arms[name]=dict(metrics(c,pp,float(np.median(ts[1:]))),moves=n,attempts=budget,audit=p.audit_physical(d,pp,model=m))
        rec=dict(r,base=metrics(c,b,0),**arms);tmp=dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec));tmp.replace(dest);rows.append(rec)
        print("test",i+1,[(k,round(v["eur"]-rec["base"]["eur"])) for k,v in arms.items()],flush=True)
    sm=dict(n=len(rows),train_coverage=covered/max(total,1.e-9),n_eligible=n_eligible,n_extra=n_extra,cap_sum=cap_sum,extra_sum=extra_sum,
            max_audit=max(r[k]["audit"] for r in rows for k in ("teacher","learn","fixed")))
    for u,v in (("learn","fixed"),("learn","teacher"),("fixed","teacher"),("teacher","base")):
        d=sm[u+"_"+v]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r[u][k]-r[v][k] for r in rows])
            d[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),wins=int(np.sum(z< -1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(sm,indent=2));print(json.dumps(sm),flush=True)

if __name__=="__main__":main()
