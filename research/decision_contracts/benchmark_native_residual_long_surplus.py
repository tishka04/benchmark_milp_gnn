"""Test longer surplus redispatch paths after demand deferral and hydro delay."""
from .benchmark_native_hydro_retime_distill import get_ctl
from .benchmark_native_hydro_retime import (
    move as delay, p, metrics, build_uc_model, T,U,V,SL,HQ,TF,
    argparse,json,logging,perf_counter,Path,np,torch,nn,
)
from .benchmark_native_decoder import TM
from .benchmark_native_commit_route_fast import extend_compiled
from .benchmark_native_fixed_substitution import move as sub
from .benchmark_native_coordinate import paths

def prepare(c,depth):
    raw=paths(c)
    ids=[np.flatnonzero(raw[:,1]==i) for i in range(len(c.st))]
    incoming=np.full((len(ids),max(map(len,ids))),-1,np.int64)
    for i,k in enumerate(ids):
        ix=np.argsort(np.where(raw[k,2]<0,0,np.where(raw[k,5]<0,1,2)),kind="stable")
        incoming[i,:len(k)]=k[ix]
    return extend_compiled(c.topology,raw,incoming,depth)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--cohort",type=Path,default=p.ROOT/"native_ramp_v1/cohort.json")
    a.add_argument("--depths",type=int,nargs="+",default=[4,6,10])
    opt=a.parse_args()
    depths=tuple(sorted(set(opt.depths)))
    if depths[0]<2 or depths[-1]>32:
        a.error("route depths must be between 2 and 32")
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1);logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads(opt.cohort.read_bytes())["test"]
    rows=[]
    for i,r in enumerate(pool):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rec=json.loads(dst.read_bytes())
            saved_depths={int(k[3:]) for k in rec if k.startswith("hop") and k[3:].isdigit()}
            if saved_depths!=set(depths):
                raise ValueError(f"{dst} has different route depths; use a new --out")
            rows.append(rec)
            continue
        d,c,b,rr,ix=get_ctl(net,recipes,r)
        assert c.costs[0]==1., "one-hour rule"
        q,f,g,_,_=delay(b[2],b[4],c.st,c.costs,rr,ix,False)
        base=(b[0]-g,b[1],q,b[3],f,b[5]);m=build_uc_model(d)
        arms=dict(base=metrics(c,base,0))
        score=(np.maximum(0.,q[T]-q[U]*c.st[:,TM,None])*c.st[:,TF,None]).ravel()
        order=np.argsort(-score,kind="stable");order=order[score[order]>1.e-8]
        for depth in (depths if i%2==0 else depths[::-1]):
            ts=[];builds=[]
            for rep in range(4):
                t=perf_counter();r2,i2=(rr,ix) if depth==4 else prepare(c,depth)
                tb=perf_counter();x,nf=q.copy(),f.copy()
                diff,n,targets,_=sub(x,nf,c.st,c.costs,r2,i2,order,1)
                ts.append(perf_counter()-t);builds.append(tb-t)
            assert np.array_equal(x[[SL,U,V,HQ]],base[2][[SL,U,V,HQ]])
            assert np.all(x[T]<=base[2][T]+1.e-9)
            pp=(base[0]+diff,base[1],x,base[3],nf,base[5])
            arms[f"hop{depth}"]=dict(metrics(c,pp,float(np.median(ts[1:]))),
                moves=n,targets=targets,paths=len(r2),setup_ms=1000*float(np.median(builds[1:])),
                audit=p.audit_physical(d,pp,model=m))
        rec=dict(r,**arms);tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,[(k,round(v["eur"]-arms["base"]["eur"]),v.get("targets")) for k,v in arms.items()],flush=True)
    names=[f"hop{depth}" for depth in depths]
    sm=dict(n=len(rows),depths=depths,max_audit=max(r[k]["audit"] for r in rows for k in names))
    pairs=[(u,"base") for u in names]+[(u,v) for i,u in enumerate(names) for v in names[:i]]
    for u,v in pairs:
        d=sm[u+"_"+v]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r[u][k]-r[v][k] for r in rows])
            d[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),wins=int(np.sum(z< -1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(sm,indent=2));print(json.dumps(sm),flush=True)

if __name__=="__main__":main()
