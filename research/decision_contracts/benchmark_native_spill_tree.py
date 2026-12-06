"""Two-pass tree dispatch for the isolated, uniform-price surplus correction."""
from .benchmark_native_spill_recut_distill import (
    static,get_models,recut,njit,np,torch,Path,argparse,json,logging,
    perf_counter,metrics,build_uc_model,audit_physical,ROOT,O,WI,WW,SO,SW,T,U,V,HQ,SL,
)

def tree(topo):
    n=len(topo); graph=[[] for _ in range(n)]
    for j,k,l,sg,c in topo:
        if l<0: continue
        j,k,l=int(j),int(k),int(l)
        graph[j].append((k,l,sg,c));graph[k].append((j,l,-sg,c))
    bfs=[0];parent=np.full(n,-1,np.int64);parent[0]=0
    line=np.full(n,-1,np.int64);sign=np.zeros(n);cap=np.zeros(n)
    for k in bfs:
        for j,l,s,c in graph[k]:
            if j==parent[k]: continue
            assert parent[j]==-1
            bfs.append(j);parent[j]=k;line[j]=l;sign[j]=-s;cap[j]=c
    assert len(bfs)==n
    return np.array(bfs),parent,line,sign,cap

@njit(cache=True)
def move(q,f,bfs,par,lin,sg,cap):
    n=len(bfs); moved=0.
    sup=np.empty(n);dem=np.empty(n);potential=np.zeros(n);req=np.zeros(n)
    sf=np.empty(n);df=np.empty(n)
    for h in range(q.shape[2]):
        for k in range(n):
            sup[k]=max(0.,q[O,k,h])
            dem[k]=max(0.,q[WI,k,h]+q[SO,k,h])
        for i in range(n-1,0,-1):
            k=bfs[i];pa=par[k];l=lin[k];signed=sg[k]*f[l,h]
            e=min(max(0.,cap[k]-signed),max(-max(0.,cap[k]+signed),sup[k]-dem[k]))
            potential[k]=e
            if e>0.:sup[pa]+=e
            else:dem[pa]-=e
        for i in range(n):
            k=bfs[i];pa=par[k]
            if i>0:
                e=potential[k];req[k]=e*(sf[pa] if e>0. else df[pa])
                f[lin[k],h]+=sg[k]*req[k]
            else:req[k]=0.
            p=min(sup[k],max(0.,dem[k]+req[k]))
            d=min(dem[k],max(0.,p-req[k]))
            sf[k]=p/sup[k] if sup[k]>0. else 0.
            df[k]=d/dem[k] if dem[k]>0. else 0.
            x=sf[k]*max(0.,q[O,k,h]);w=df[k]*max(0.,q[WI,k,h]);s=df[k]*max(0.,q[SO,k,h])
            q[O,k,h]-=x;q[WI,k,h]-=w;q[SO,k,h]-=s;q[WW,k,h]+=w;q[SW,k,h]+=s
            moved+=x
    return moved


@njit(cache=True,inline="always")
def fixed_clip(x,lo,hi):
    # Inputs (x,lo,hi); W=((1,-1,0),(1,0,-1)), Wout=(1,-1), skip=lo.
    return lo + (max(0.,x-lo)-max(0.,x-hi))

@njit(cache=True,inline="always")
def programmed_min(x,y):
    # Inputs (x,y)>=0; W=((1,0),(1,-1)), Wout=(1,-1).
    return max(0.,x)-max(0.,x-y)

@njit(cache=True)
def graph_layer(q,f,bfs,par,lin,sg,cap,programmed):
    """Fixed affine/ReLU graph circuit, with topology-supplied schedule."""
    n=len(bfs);moved=0.
    sup=np.empty(n);dem=np.empty(n);pot=np.zeros(n);req=np.zeros(n)
    sb=np.empty(n);db=np.empty(n)
    for h in range(q.shape[2]):
        for k in range(n):
            sup[k]=max(0.,q[O,k,h]);dem[k]=max(0.,q[WI,k,h])+max(0.,q[SO,k,h])
        for i in range(n-1,0,-1):
            k=bfs[i];pa=par[k];p=sg[k]*f[lin[k],h]
            lo=-max(0.,cap[k]+p);hi=max(0.,cap[k]-p)
            x=sup[k]-dem[k]
            e=fixed_clip(x,lo,hi) if programmed else min(hi,max(lo,x))
            pot[k]=e
            sup[pa]+=max(0.,e);dem[pa]+=max(0.,-e)
        for i in range(n):
            k=bfs[i];pa=par[k];e=pot[k]
            if i==0:
                req[k]=0.
            else:
                t=max(0.,e);u=max(0.,-e)
                a=programmed_min(sb[pa],t) if programmed else min(sb[pa],t)
                b=programmed_min(db[pa],u) if programmed else min(db[pa],u)
                sb[pa]=max(0.,sb[pa]-a);db[pa]=max(0.,db[pa]-b)
                req[k]=a-b
                f[lin[k],h]+=sg[k]*req[k]
            # Allocate the required net exchange at this node's interface.
            d=max(0.,dem[k]+req[k])
            a=programmed_min(sup[k],d) if programmed else min(sup[k],d)
            b=max(0.,a-req[k])
            u=max(0.,q[O,k,h]);v=max(0.,q[WI,k,h]);z=max(0.,q[SO,k,h])
            if programmed:
                x=programmed_min(a,u);w=programmed_min(b,v);ss=programmed_min(max(0.,b-w),z)
            else:
                x=min(a,u);w=min(b,v);ss=min(max(0.,b-w),z)
            q[O,k,h]-=x;q[WI,k,h]-=w;q[SO,k,h]-=ss;q[WW,k,h]+=w;q[SW,k,h]+=ss
            moved+=x
            sb[k]=max(0.,a-x);db[k]=max(0.,b-w-ss)
    return moved

@njit(cache=True)
def cut(q,f,bfs,par,lin,sg,cap):
    # Independent min-cut certificate: state L puts node on source side;
    # state R on sink side. Source-zone arc has cap O; zone-sink arc cap WI+SO.
    n=len(bfs);ret=0.;lft=np.empty(n);rgt=np.empty(n)
    for h in range(q.shape[2]):
        for k in range(n):
            lft[k]=max(0.,q[WI,k,h]+q[SO,k,h]);rgt[k]=max(0.,q[O,k,h])
        for i in range(n-1,0,-1):
            k=bfs[i];pa=par[k];x=sg[k]*f[lin[k],h]
            lft[pa]+=min(lft[k],rgt[k]+max(0.,cap[k]+x))
            rgt[pa]+=min(rgt[k],lft[k]+max(0.,cap[k]-x))
        k=bfs[0];ret+=min(lft[k],rgt[k])
    return ret

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--cohort",type=Path,default=ROOT/"native_ramp_v1/cohort.json")
    opt=a.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1);net,recipes=get_models();rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists(): rows.append(json.loads(dst.read_bytes()));continue
        d,c,b,rr,ix=static(net,recipes,r);p=tree(c.topology)
        priced=c.costs[6]>c.costs[4]
        bound=cut(b[2],b[4],*p) if priced else 0.
        m=build_uc_model(d);rec=dict(r,base=metrics(c,b,0.),cut_mwh=bound); arrays={}
        names=("routed","proportional","graph","programmed_graph")
        for name in (names if i%2==0 else names[::-1]):
            ts=[]
            for _ in range(5):
                t=perf_counter();q,f=b[2].copy(),b[4].copy()
                x=0.
                if priced:
                    if name=="routed": x=recut(q,f,rr,ix,True)
                    elif name=="proportional": x=move(q,f,*tree(c.topology))
                    else: x=graph_layer(q,f,*tree(c.topology),name=="programmed_graph")
                ts.append(perf_counter()-t)
            assert np.array_equal(q[[SL,T,U,V,HQ]],b[2][[SL,T,U,V,HQ]])
            assert x<=bound+1.e-6
            if name!="routed": assert abs(x-bound)<=1.e-6, (name,x,bound)
            arrays[name]=(q,f)
            plan=(b[0]-(c.costs[6]-c.costs[4])*x,b[1],q,b[3],f,b[5])
            rec[name]=dict(metrics(c,plan,float(np.median(ts[1:]))),mwh=x,
                           audit=audit_physical(d,plan,model=m))
        rec["programmed_error"]=max(float(np.max(np.abs(a-b))) for a,b in zip(arrays["graph"],arrays["programmed_graph"]))
        assert rec["programmed_error"]<1.e-7
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec);print(i+1,round(rec["programmed_graph"]["mwh"]-rec["routed"]["mwh"]),flush=True)
    report=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("routed","proportional","graph","programmed_graph")),
        max_programmed_error=max(r["programmed_error"] for r in rows),
        max_cut_difference_mwh=max(abs(r["programmed_graph"]["mwh"]-r["cut_mwh"]) for r in rows))
    for k in ("eur","ens","direct_co2_t","seconds","mwh"):
        x=np.array([r["programmed_graph"][k]-r["routed"][k] for r in rows])
        report[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                       improved=int(np.sum((x if k=="mwh" else -x)>1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2));print(report,flush=True)

if __name__=="__main__":main()

