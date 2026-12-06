"""Fixed ReLU weights for surplus feasibility and a rank-only hybrid."""
from .benchmark_native_surplus_distill import (
    np, torch, nn, p, state, features, prepare, bounded, ref, build_uc_model,
    metrics, T, SL, U, V, HQ, logging, perf_counter, json, argparse, Path,
)

def fixed(qty_a,qty_b):
    # min(a,b)=ReLU(a)-ReLU(a-b) for nonnegative a; the weights
    # are [[1,0],[1,-1]], [1,-1], and biases are all zero.
    return np.maximum(qty_a,0.)-np.maximum(qty_a-qty_b,0.)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--cohort",type=Path,default=p.ROOT/"native_ramp_v1/cohort.json")
    o=a.parse_args();o.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1);logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    from .benchmark_native_surplus_distill import model
    mod=model(); ck=torch.load(p.ROOT/"native_surplus_distill_v1/model.pt",weights_only=True)
    mod.load_state_dict(ck["state"]);mod.eval();mu,sd=ck["mean"],ck["std"]
    pool=json.loads(o.cohort.read_bytes())["test"];rows=[]
    for i,r in enumerate(pool):
        dest=o.out/(r["scenario_id"]+".json")
        if dest.exists():rows.append(json.loads(dest.read_bytes()));continue
        d,c,b=state(net,recipes,r);m=build_uc_model(d)
        arms={};plans={}
        ordernames=("fixed","learn","wsp_same","wsp_rank","teacher")
        for name in (ordernames if i%2==0 else ordernames[::-1]):
            times=[]
            for _ in range(4):
                t=perf_counter();rr,ix=prepare(c,10)
                if name=="teacher":q,f,delta,n,budget=ref(c,b,rr,ix)
                else:
                    x,mw,co,head,caps=features(c,b[2],b[4])
                    if name=="fixed":
                        qty=mw;score=qty*co
                    else:
                        with torch.no_grad():zz=mod((torch.from_numpy(x)-mu)/sd)
                        raw=np.expm1(np.clip(zz[:,1].numpy(),0,14)).astype(np.float64)
                        conf=torch.sigmoid(zz[:,0]).numpy()
                        if name=="learn":
                            qty=np.minimum(mw,raw);score=qty*co*conf
                        else:
                            # Functionally exact programmed physics followed by either
                            # learned magnitude cap or frozen physical magnitude.
                            lim=fixed(head.ravel(),caps[2].ravel())
                            if name=="wsp_same":
                                qty=fixed(raw,lim);score=qty*co*conf
                            else:
                                qty=lim;score=qty*co*conf
                    order=np.argsort(-score,kind="stable");order=order[score[order]>1.e-8]
                    q,f=b[2].copy(),b[4].copy()
                    delta,n,budget,_=bounded(q,f,c.st,c.costs,rr,ix,order,1,qty)
                times.append(perf_counter()-t)
            assert np.array_equal(q[[SL,U,V,HQ]],b[2][[SL,U,V,HQ]])
            pp=(b[0]+delta,b[1],q,b[3],f,b[5])
            plans[name]=(q,f)
            arms[name]=dict(metrics(c,pp,float(np.median(times[1:]))),moves=n,attempts=budget,audit=p.audit_physical(d,pp,model=m))
        err=max(float(np.max(np.abs(x-y))) for x,y in zip(plans["learn"],plans["wsp_same"]))
        assert err<=1.e-7 and arms["learn"]["moves"]==arms["wsp_same"]["moves"]
        rec=dict(r,base=metrics(c,b,0),parity=err,**arms);tmp=dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec));tmp.replace(dest);rows.append(rec)
        print(i+1,[(k,round(v["eur"]-arms["fixed"]["eur"])) for k,v in arms.items()],flush=True)
    out={"n":len(rows),"max_parity":max(r["parity"] for r in rows),
         "max_audit":max(r[k]["audit"] for r in rows for k in ordernames)}
    for u,v in (("wsp_same","learn"),("wsp_rank","learn"),("wsp_rank","fixed"),("learn","fixed"),
                ("fixed","teacher"),("teacher","base")):
        d=out[u+"_"+v]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r[u][k]-r[v][k] for r in rows])
            d[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),wins=int(np.sum(z< -1.e-6)))
    (o.out/"summary.json").write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)

if __name__=="__main__":main()

