"""Convert remaining water spill to same-hour turbine release."""
from .benchmark_native_hydro_retime_distill import get_ctl
from .benchmark_native_hydro_retime import (
    move as delay, p, metrics, build_uc_model, down_room, room_path, send_path,
    T,U,V,SL,H,HQ,HC,TF,argparse,json,logging,perf_counter,Path,np,njit,torch,nn,
)
from .benchmark_native_decoder import HS
from .benchmark_native_dr_thermal import short

@njit(cache=True)
def convert(q0,f0,st,par,rr,ix):
    q,f=q0.copy(),f0.copy()
    dt=par[0];saved=0.;energy=0.;edits=0
    order=np.argsort(st[:,TF])[::-1]
    for k in order:
        gain=st[k,TF]+par[5]
        if gain<=0:continue
        for t in range(q.shape[2]):
            remaining=down_room(q,st,k,t,t+1)
            if remaining<.05:continue
            for ri in ix[k]:
                if ri<0 or remaining<.05:break
                dest=rr[ri];h=int(dest[0,0])
                if q[HS,h,t]<.05:continue
                x=min(q[HS,h,t],st[h,HC]-q[H,h,t],remaining,room_path(f,dest,t))
                if x<.05:continue
                q[H,h,t]+=x;q[HS,h,t]-=x;q[T,k,t]-=x
                send_path(f,dest,t,x)
                saved+=dt*x*gain;energy+=dt*x;edits+=1;remaining-=x
    return q,f,saved,energy,edits

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True)
    opt=a.parse_args();opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1);logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads((p.ROOT/"native_ramp_v1/cohort.json").read_bytes())["test"]
    rows=[]
    for i,r in enumerate(pool):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():rows.append(json.loads(dst.read_bytes()));continue
        d,c,b,rr,ix=get_ctl(net,recipes,r);m=build_uc_model(d);r2=short(rr,ix)
        # Compare same-hour conversion alone and with the frozen delay rule.
        q,f,g,_,_=delay(b[2],b[4],c.st,c.costs,rr,ix,False)
        base=(b[0]-g,b[1],q,b[3],f,b[5])
        arms=dict(base=metrics(c,base,0),pre_delay=metrics(c,b,0))
        choices=("spill_pre","spill_after2","spill_after4")
        for arm in (choices if i%2==0 else choices[::-1]):
            start=b if arm=="spill_pre" else base
            aa=(start[2],start[4],c.st,c.costs,rr,r2 if arm=="spill_after2" else ix)
            ns=[]
            for j in range(5):
                t=perf_counter();x,nf,sv,e,n=convert(*aa);ns.append(perf_counter()-t)
            assert np.array_equal(x[[SL,U,V,HQ]],start[2][[SL,U,V,HQ]])
            pp=(start[0]-sv,start[1],x,start[3],nf,start[5])
            arms[arm]=dict(metrics(c,pp,float(np.median(ns[1:]))),energy=float(e),moves=n,audit=p.audit_physical(d,pp,model=m))
        rec=dict(r,**arms);tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,[(k,round(arms[k]["energy"],2),arms[k]["moves"]) for k in choices],flush=True)
    sm=dict(n=len(rows),max_audit=max(r[k]["audit"] for r in rows for k in choices))
    for u,v in (("spill_pre","pre_delay"),("spill_after2","base"),("spill_after4","base"),("spill_after4","spill_after2")):
        d=sm[u+"_"+v]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r[u][k]-r[v][k] for r in rows])
            d[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),wins=int(np.sum(z< -1.e-6)))
        d["median_recovered_mwh"]=float(np.median([r[u]["energy"] for r in rows]))
    (opt.out/"summary.json").write_text(json.dumps(sm,indent=2));print(json.dumps(sm),flush=True)

if __name__=="__main__":main()
