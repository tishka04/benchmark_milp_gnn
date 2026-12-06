"""Distill explicit DR correction atoms, then decode only selected proposals."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from torch import nn
from .benchmark_native_dr_thermal import (
    p,source,storage,metrics,down_room,room_path,send_path,build_uc_model,
    T,U,V,DS,DX,DB,DA,SL,O,WI,WW,SO,SW,DM,DR,TF,
)
from .benchmark_native_dr_thermal_screened import move_screened
from .benchmark_native_dr_thermal_teacher import teach

@njit(cache=True)
def cap(q,f,b,st,dyn,par,bc,prices,rr,active,k,t,di,late,si,w,bb):
    dest=rr[di];src=rr[si]
    j=int(dest[0,0]);s=int(src[0,0])
    if q[DX,j,t]>1.e-9 or q[DA,j,late]>.5:return 0.
    if q[DA,j,t]<.5 and active[j]>=st[j,DM]-1.e-9:return 0.
    lim=dyn[j,t,5];ramp=st[j,DR]
    if t>0:lim=min(lim,q[DS,j,t-1]+ramp)
    lim=min(lim,q[DS,j,t+1]+ramp)
    return min(lim-q[DS,j,t], down_room(q,st,k,t,t+1), room_path(f,dest,t),
               dyn[j,late,5]*par[11]-q[DX,j,late],q[w,s,late],
               room_path(f,src,late),bc[j,t,bb]-b[j,t,bb])

@njit(cache=True)
def atoms(q,f,b,st,dyn,par,bc,prices,rr,ix):
    active=q[DA].sum(axis=1)
    n=0;limit=2048
    ids=np.empty((limit,7),np.int32)
    feat=np.empty((limit,14),np.float32)
    for t in range(q.shape[2]-1):
        for k in range(len(st)):
            thermal=down_room(q,st,k,t,t+1)
            if thermal<.05:continue
            for di in ix[k]:
                if di<0:break
                dest=rr[di];j=int(dest[0,0])
                if q[DX,j,t]>1.e-9:continue
                if q[DA,j,t]<.5 and active[j]>=st[j,DM]-1.e-9:continue
                if dyn[j,t,5]-q[DS,j,t]<.05 or room_path(f,dest,t)<.05:continue
                for late in range(t+1,q.shape[2]):
                    if q[DA,j,late]>.5 or dyn[j,late,5]*par[11]-q[DX,j,late]<.05:continue
                    for si in ix[j]:
                        if si<0:break
                        src=rr[si];s=int(src[0,0])
                        for w in (O,WW,SW):
                            if q[w,s,late]<.05:continue
                            gain=st[k,TF]+(par[6] if w==O else par[4])
                            for bb in range(len(prices)):
                                if gain<=prices[bb]:continue
                                x=cap(q,f,b,st,dyn,par,bc,prices,rr,active,k,t,di,late,si,w,bb)
                                # .05 covers moves after another atom activates this period.
                                if x<.05:continue
                                if n==limit:
                                    limit*=2
                                    i2=np.empty((limit,7),np.int32);i2[:n]=ids;ids=i2
                                    f2=np.empty((limit,14),np.float32);f2[:n]=feat;feat=f2
                                ids[n,0]=k;ids[n,1]=t;ids[n,2]=di;ids[n,3]=late
                                ids[n,4]=si;ids[n,5]=w;ids[n,6]=bb
                                feat[n,0]=np.log1p(x)
                                feat[n,1]=np.log1p(gain-prices[bb])
                                feat[n,2]=np.log1p(thermal)
                                feat[n,3]=np.log1p(q[w,s,late])
                                feat[n,4]=np.log1p(dyn[j,t,5])
                                feat[n,5]=np.log1p(dyn[j,late,5]*par[11])
                                feat[n,6]=t/24.;feat[n,7]=(late-t)/24.
                                feat[n,8]=np.count_nonzero(dest[1:,0]>=0)/4.
                                feat[n,9]=np.count_nonzero(src[1:,0]>=0)/4.
                                feat[n,10]=q[DA,j,t]
                                feat[n,11]=st[j,DM]-active[j]
                                feat[n,12]=1. if w==O else 0.
                                feat[n,13]=bb/max(1,len(prices)-1)
                                n+=1
    return ids[:n].copy(),feat[:n].copy()

@njit(cache=True)
def decode(q0,f0,b0,st,dyn,par,bc,prices,rr,ids,requested):
    q,f,b=q0.copy(),f0.copy(),b0.copy()
    active=q[DA].sum(axis=1)
    gain=0.;moves=0
    for i in range(len(ids)):
        k,t,di,late,si,w,bb=ids[i]
        j=int(rr[di,0,0]);s=int(rr[si,0,0])
        x=min(requested[i],cap(q,f,b,st,dyn,par,bc,prices,rr,active,k,t,di,late,si,w,bb))
        margin=st[k,TF]-prices[bb]+(par[6] if w==O else par[4])
        if x<(.05 if q[DA,j,t]>.5 else .1) or margin<=0:continue
        if q[DA,j,t]<.5:q[DA,j,t]=1.;active[j]+=1.
        b[j,t,bb]+=x
        q[DS,j,t]+=x;q[DX,j,late]+=x;q[T,k,t]-=x
        q[w,s,late]-=x
        if w==WW:q[WI,s,late]+=x
        if w==SW:q[SO,s,late]+=x
        for h in range(t,late):q[DB,j,h]+=par[0]*x
        send_path(f,rr[di],t,x);send_path(f,rr[si],late,x)
        gain+=par[0]*x*margin;moves+=1
    return q,f,b,gain,moves

def get(c,b,rr):
    return b[2],b[4],b[3],c.st,c.dyn,c.costs,c.block,c.dr_cost,rr

def plan(base,q,f,b,gu):
    assert np.array_equal(q[[SL,U,V]],base[2][[SL,U,V]])
    assert np.array_equal(q[DB,:,-1],base[2][DB,:,-1])
    return (base[0]-gu,base[1],q,b,f,base[5])


from numba import njit

@njit(cache=True)
def diversify(at,rr,score_order,nzone,nt,budget):
    """Expand coverage before spending another proposal on the same bottleneck."""
    used=np.zeros(len(at),np.bool_)
    thermal=np.zeros((nzone,nt),np.int32)
    spill=np.zeros((nzone,nt),np.int32)
    deferred=np.zeros((nzone,nt),np.int32)
    recovery=np.zeros((nzone,nt),np.int32)
    ans=np.empty(min(budget,len(at)),np.int64)
    picked=0
    for quota in (1,2,4,8,budget):
        for i in score_order:
            if picked==len(ans):return ans
            if used[i]:continue
            k,t,di,late,si,w,bb=at[i]
            j=int(rr[di,0,0]);s=int(rr[si,0,0])
            if thermal[k,t]>=quota or spill[s,late]>=quota or deferred[j,t]>=quota or recovery[j,late]>=quota:continue
            ans[picked]=i;picked+=1;used[i]=True
            thermal[k,t]+=1;spill[s,late]+=1;deferred[j,t]+=1;recovery[j,late]+=1
    assert picked==len(ans)
    return ans




def conflicts(args, ids, req, realized, n):
    """Bound a fixed proposal set using disjoint monotone resource budgets."""
    from .benchmark_native_decoder import TM
    from collections import defaultdict
    q,f,blocks,st,dyn,par,bc,prices,rr=args
    gt=defaultdict(list);gd=defaultdict(list);gb=defaultdict(list)
    gr=defaultdict(list);gs=defaultdict(list)
    dt=par[0]
    nominal=frozen=0.
    active=q[DA].sum(axis=1)
    for (k,t,di,late,si,w,bb),volume in zip(ids,req,strict=True):
        j=int(rr[di,0,0]);s=int(rr[si,0,0])
        thermal=max(0.,q[T,k,t]-q[U,k,t]*st[k,TM])*dt
        deferred=max(0.,dyn[j,t,5]-q[DS,j,t])*dt
        tier=max(0.,bc[j,t,bb]-blocks[j,t,bb])*dt
        recover=max(0.,dyn[j,late,5]*par[11]-q[DX,j,late])*dt
        spill=max(0.,q[w,s,late])*dt
        u=min(volume*dt,thermal,deferred,tier,recover,spill)
        gain=st[k,TF]-prices[bb]+(par[6] if w==O else par[4])
        nom0=max(0.,min(volume,cap(*args,active,k,t,di,late,si,w,bb)))*dt*gain
        frozen+=nom0
        nominal+=u*gain
        for g,key,room in ((gt,(k,t),thermal),(gd,(j,t),deferred),(gb,(j,t,bb),tier),
                           (gr,(j,late),recover),(gs,(s,late,w),spill)):
            g[key].append((float(gain),float(u),float(room)))
    def bound(group):
        total=over=0.;n_over=0
        for entries in group.values():
            room=entries[0][2]
            excess=max(0.,sum(u for _,u,_ in entries)-room)
            over+=excess;n_over+=excess>1.e-7
            for gain,u,r in sorted(entries,reverse=True):
                x=min(u,room);room-=x;total+=x*gain
        return float(total),float(over),n_over
    rs={k:bound(vv) for k,vv in (("thermal",gt),("shed",gd),("tier",gb),("recover",gr),("spill",gs))}
    upper=min((v[0] for v in rs.values()),default=0.)
    assert realized<=upper+1.e-5,(realized,upper,rs)
    return dict(realized_eur=float(realized),admitted=int(n),nominal_eur=float(nominal),frozen_eur=float(frozen),
                upper_eur=upper,loss_bound_eur=max(0.,nominal-upper),
                resource_diagnostic={k:dict(upper_eur=r[0],excess_mwh=r[1],overloaded_groups=r[2]) for k,r in rs.items()})


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",required=True,type=Path)
    a.add_argument("--student",required=True,type=Path)
    a.add_argument("--cohort",required=True,type=Path)
    opt=a.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(43189);torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads(opt.cohort.read_bytes())
    ck=torch.load(opt.student,weights_only=True);mu=ck["mean"];sd=ck["std"]
    mod=nn.Sequential(nn.Linear(14,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))
    mod.load_state_dict(ck["state"]);mod.eval()
    rows=[]
    for i,r in enumerate(pool["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():rows.append(json.loads(dst.read_bytes()));continue
        d,c,b,rr,ix=source(net,recipes,r);base,_=storage(c,b,rr,ix);args=get(c,base,rr)
        milp_model=build_uc_model(d)
        arms={}
        for name in (("fixed","learn","fixed_div","learn_div","teacher") if i%2==0 else ("teacher","learn_div","fixed_div","learn","fixed")):
            times=[]
            for j in range(3):
                ta=perf_counter();count=None;used=None
                if name=="teacher":q,f,b,g,_,moves=move_screened(*args,ix,True)
                else:
                    at,x=atoms(*args,ix);count=len(at)
                    cap0=np.expm1(x[:,0].astype(np.float64))
                    margin=np.expm1(x[:,1].astype(np.float64))
                    if name.startswith("learn"):
                        with torch.no_grad():zz=mod((torch.from_numpy(x)-mu)/sd)
                        qty=np.minimum(cap0,np.expm1(np.maximum(zz[:,1].numpy(),0.)))
                        score=qty*margin*torch.sigmoid(zz[:,0]).numpy()
                    else:score=cap0*margin;qty=np.full(len(x),1.e12)
                    rank=np.argsort(-score,kind="stable")
                    sel=diversify(at,rr,rank,len(c.st),base[2].shape[2],128) if name.endswith("_div") else rank[:128]
                    sel=sel[np.argsort(at[sel,1],kind="stable")]
                    used=len(sel);q,f,b,g,moves=decode(*args,at[sel],qty[sel])
                times.append(perf_counter()-ta)
            pp=plan(base,q,f,b,g)
            meta={} if name=="teacher" else conflicts(args,at[sel],qty[sel],g,moves)
            arms[name]=dict(metrics(c,pp,float(np.median(times[1:]))),moves=moves,proposals=used,candidates=count,audit=p.audit_physical(d,pp,model=milp_model),conflict=meta)
        out=dict(r,base=metrics(c,base,0),**arms)
        temp=dst.with_suffix(".tmp");temp.write_text(json.dumps(out));temp.replace(dst)
        rows.append(out)
        print("test",i+1,[(k,round(out[k]["eur"]-out["base"]["eur"]),out[k]["moves"],out[k]["candidates"]) for k in arms],flush=True)
    sm=dict(n=len(rows),
            max_audit=max(r[k]["audit"] for r in rows for k in ("teacher","learn","fixed","learn_div","fixed_div")))
    for u,v in (("learn_div","learn"),("fixed_div","fixed"),("learn_div","fixed_div"),("learn_div","teacher"),("fixed_div","teacher")):
        d=sm[u+"_"+v]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r[u][k]-r[v][k] for r in rows])
            d[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),wins=int(np.sum(z< -1.e-6)))
    for name in ("learn","fixed","learn_div","fixed_div"):
        res=[r[name]["conflict"] for r in rows if r[name]["proposals"]]
        sm[name+"_diagnostic"]={
            "nonempty":len(res),
            "median_nom_eur":float(np.median([r["nominal_eur"] for r in res])),
            "median_frozen_eur":float(np.median([r["frozen_eur"] for r in res])),
            "median_upper_eur":float(np.median([r["upper_eur"] for r in res])),
            "median_realized_eur":float(np.median([r["realized_eur"] for r in res])),
            "median_accepted":float(np.median([r["admitted"] for r in res])),
            "median_upper_nominal":float(np.median([r["upper_eur"]/r["nominal_eur"] for r in res if r["nominal_eur"]>0])),
            "median_excess_mwh":{k:float(np.median([r["resource_diagnostic"][k]["excess_mwh"] for r in res]))
                                 for k in ("thermal","shed","tier","recover","spill")}}
    (opt.out/"summary.json").write_text(json.dumps(sm,indent=2));print(json.dumps(sm),flush=True)

if __name__=="__main__":main()
