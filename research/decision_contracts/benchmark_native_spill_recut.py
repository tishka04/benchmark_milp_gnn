"""Replace costly overgeneration disposal with cheaper renewable curtailment, without changing service."""
from time import perf_counter
from numba import njit
from .benchmark_native_surplus_gnn import get_models
from .benchmark_native_residual_long_surplus import torch,np,get_ctl,delay,prepare,sub,T,U,TF,TM,build_uc_model
from .benchmark_native_decoder import O,SO,SW,WI,WW,SL,V,HQ
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_storage import ROOT,metrics
from .benchmark_native_service import audit_physical
import argparse,json
from pathlib import Path

@njit(cache=True)
def recut(q,f,rr,ix,spatial):
    moved=0.
    for h in range(q.shape[2]):
        for k in range(q.shape[1]):
            x=min(q[O,k,h],q[WI,k,h]+q[SO,k,h])
            if x<=1e-8: continue
            w=min(x,q[WI,k,h]); s=x-w
            q[O,k,h]-=x; q[WI,k,h]-=w; q[SO,k,h]-=s; q[WW,k,h]+=w; q[SW,k,h]+=s
            moved+=x
        if not spatial: continue
        for k in range(q.shape[1]):
            for ri in ix[k]:
                need=q[WI,k,h]+q[SO,k,h]
                if ri<0 or need<=1e-8: break
                r=rr[ri]; j=int(r[0,0])
                if j==k or q[O,j,h]<=1e-8: continue
                x=min(q[O,j,h],need,room_path(f,r,h))
                if x<=1e-8: continue
                w=min(x,q[WI,k,h]); s=x-w
                q[O,j,h]-=x; q[WI,k,h]-=w; q[SO,k,h]-=s; q[WW,k,h]+=w; q[SW,k,h]+=s
                send_path(f,r,h,x)
                moved+=x
    return moved

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--cohort",type=Path,default=ROOT/"native_ramp_v1/cohort.json")
    import logging
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    opt=a.parse_args(); opt.out.mkdir(parents=True,exist_ok=True)
    net,recipes=get_models(); torch.set_num_threads(1)
    pool=json.loads(opt.cohort.read_bytes())["test"]
    rows=[]
    for r in pool:
        file=opt.out/(r["scenario_id"]+".json")
        if file.exists(): rows.append(json.loads(file.read_bytes())); continue
        d,c,b,rr,ix=get_ctl(net,recipes,r)
        assert c.costs[0]==1.
        q,f,g,_,_=delay(b[2],b[4],c.st,c.costs,rr,ix,False)
        rr,ix=prepare(c,14)
        score=(np.maximum(0.,q[T]-q[U]*c.st[:,TM,None])*c.st[:,TF,None]).ravel()
        order=np.argsort(-score,kind="stable")
        diff,*_=sub(q,f,c.st,c.costs,rr,ix,order[score[order]>1.e-8],1)
        base=(b[0]-g+diff,b[1],q,b[3],f,b[5]); record=dict(r,base=metrics(c,base,0))
        m=build_uc_model(d)
        for name,spatial in (("local",False),("spatial",True)):
            times=[]
            for n in range(4):
                start=perf_counter(); x,nf=q.copy(),f.copy()
                change=recut(x,nf,rr,ix,spatial) if c.costs[6]>c.costs[4] else 0.
                times.append(perf_counter()-start)
            assert np.array_equal(x[[T,U,V,HQ,SL]],q[[T,U,V,HQ,SL]])
            plan=(base[0]-(c.costs[6]-c.costs[4])*change,b[1],x,b[3],nf,b[5])
            record[name]=dict(metrics(c,plan,float(np.median(times[1:]))),mwh=change,audit=audit_physical(d,plan,model=m))
        tmp=file.with_suffix(".tmp"); tmp.write_text(json.dumps(record));tmp.replace(file)
        rows.append(record); print(len(rows),[(n,round(record[n]["mwh"])) for n in ("local","spatial")],flush=True)
    report=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("local","spatial")))
    for n,b in (("local","base"),("spatial","base"),("spatial","local")):
        report[n+"_"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            x=np.array([r[n][k]-r[b][k] for r in rows])
            report[n+"_"+b][k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),wins=int(np.sum(x< -1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2));print(report,flush=True)

if __name__=="__main__": main()

