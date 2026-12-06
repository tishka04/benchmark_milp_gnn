"""Does physical thermal redispatch benefit from the headroom left by surplus routing?"""
from .benchmark_native_spill_tree import (
    static,tree,graph_layer,recut,get_models,ROOT,metrics,build_uc_model,audit_physical,
    torch,np,Path,argparse,json,logging,perf_counter,T,U,V,HQ,SL,
)
from .benchmark_native_spill_recut import sub,TF,TM

NAMES=("graph_once","base_thermal_graph","greedy_thermal_graph","graph_thermal_graph")
def correct(name,c,b,rr,ix):
    q,f=b[2].copy(),b[4].copy()
    priced=c.costs[6]>c.costs[4]
    tr=tree(c.topology);m0=m1=sub_mwh=edit=0.
    if priced:
        if name=="greedy_thermal_graph":m0=recut(q,f,rr,ix,True)
        elif name in ("graph_once","graph_thermal_graph"):m0=graph_layer(q,f,*tr,True)
    if name!="graph_once":
        score=(np.maximum(0.,q[T]-q[U]*c.st[:,TM,None])*c.st[:,TF,None]).ravel()
        order=np.argsort(-score,kind="stable");order=order[score[order]>1.e-8]
        edit,_,_,sub_mwh=sub(q,f,c.st,c.costs,rr,ix,order,1)
        if priced:m1=graph_layer(q,f,*tr,True)
    eur=b[0]+edit-(c.costs[6]-c.costs[4])*(m0+m1)
    return (eur,b[1],q,b[3],f,b[5]),sub_mwh

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--cohort",type=Path,default=ROOT/"native_ramp_v1/cohort.json")
    opt=a.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1);net,recipes=get_models();rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():rows.append(json.loads(dst.read_bytes()));continue
        t=perf_counter();d,c,b,rr,ix=static(net,recipes,r);up=perf_counter()-t
        m=build_uc_model(d);rec=dict(r,base=metrics(c,b,0.),upstream_one_pass_seconds=up)
        for nm in (NAMES if i%2==0 else NAMES[::-1]):
            ts=[]
            for _ in range(4):
                t=perf_counter();plan,mwh=correct(nm,c,b,rr,ix);ts.append(perf_counter()-t)
            assert np.array_equal(plan[2][[U,V,HQ,SL]],b[2][[U,V,HQ,SL]])
            assert np.all(plan[2][T]<=b[2][T]+1.e-7)
            rec[nm]=dict(metrics(c,plan,float(np.median(ts[1:]))),mwh=mwh,
                         audit=audit_physical(d,plan,model=m))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec);print(i+1,[(n,round(rec[n]["eur"]-rec["graph_once"]["eur"]),round(rec[n]["mwh"])) for n in NAMES],flush=True)
    report=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in NAMES))
    for a,b in [(a,"graph_once") for a in NAMES[1:]]+[("graph_thermal_graph","greedy_thermal_graph"),("graph_thermal_graph","base_thermal_graph")]:
        z={}
        for k in ("eur","direct_co2_t","ens","seconds","mwh"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            z[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                      wins=int((x<-1.e-6).sum()),losses=int((x>1.e-6).sum()))
        report[a+"__"+b]=z
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2));print(report,flush=True)

if __name__=="__main__":main()

