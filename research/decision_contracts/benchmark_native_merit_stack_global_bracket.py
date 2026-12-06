"""Test direct hourly-vs-daily carbon bracketing with shared price thresholds."""
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from .native_merit_stack_compiled import clear_compiled
from time import perf_counter
import numpy as np
import torch

from .benchmark_native_whole_day_clean_commitment import a,build,CAP,correction,renewable_cover,prepare
from .benchmark_native_decoder import (
    T,U,V,N,SO,SW,WI,WW,O,SL,NK,NM,NC,TC,TM,TR,TS,TD,TP,TU,TF,S,W)
EPS=1.e-7

def box(old,lo,hi,ramp):
    diff=np.diff(old,axis=1)
    margin=np.maximum(0.,ramp[:,None]-np.abs(diff))
    slack=np.full_like(old,np.inf)
    slack[:,:-1]=.5*margin
    slack[:,1:]=np.minimum(slack[:,1:],.5*margin)
    return np.maximum(lo,old-slack),np.minimum(hi,old+slack)

def bands(c,x):
    st=c.st; p=x[T]; u=x[U];on=u>.5
    lo=st[:,TM,None]*on;hi=st[:,TC,None]*on
    prev=np.c_[st[:,TU],u[:,:-1]]>.5
    hi=np.where(on&~prev,np.minimum(hi,st[:,TS,None]),hi)
    hi[:,:-1]=np.where(on[:,:-1]&~on[:,1:],np.minimum(hi[:,:-1],st[:,TD,None]),hi[:,:-1])
    hi[:,0]=np.where(on[:,0]&prev[:,0],np.minimum(hi[:,0],st[:,TP]+st[:,TR]),hi[:,0])
    lo[:,0]=np.where(on[:,0]&prev[:,0],np.maximum(lo[:,0],st[:,TP]-st[:,TR]),lo[:,0])
    # Terminal and startup/shutdown boxes already protect transitions where
    # either endpoint is off; suppress artificial margin reductions there.
    diff=np.abs(np.diff(p,axis=1))
    elastic=np.where(on[:,1:]&on[:,:-1],np.maximum(0.,st[:,TR,None]-diff)*.5,np.inf)
    slack=np.full_like(p,np.inf)
    slack[:,:-1]=elastic;slack[:,1:]=np.minimum(slack[:,1:],elastic)
    th=(np.maximum(lo,p-slack),np.minimum(hi,p+slack))
    nu=box(x[N],st[:,NM,None],st[:,NC,None],.5*st[:,NC])
    return th,nu

def trim(stack,qty,take,values):
    # All marginals sorted cheap-to-expensive. Remove exactly qty from
    # the cheap head (commit it) or the expensive tail (discard it).
    while qty>EPS and stack:
        j=0 if take else -1
        price,z,k,available=stack[j]
        used=min(qty,available)
        if take:values[z,k]+=used
        qty-=used;available-=used
        if available<=EPS:stack.pop(j)
        else:stack[j]=(price,z,k,available)
    return qty<=1.e-5

def clear_hour(c,net,lo,hi,prices):
    # Subtree export as a convex merit stack. Start at its lowest
    # injection, merge offers, and enforce signed line limits before
    # it can offer any extra energy to the parent.
    n=len(net)
    values=lo.copy()
    floor=net+values.sum(1)
    stacks=[[] for _ in range(n)]
    for z in range(n):
        stacks[z]=[(prices[z,k],z,k,hi[z,k]-lo[z,k])
                   for k in range(lo.shape[1]) if hi[z,k]-lo[z,k]>EPS]
    for node,parent,line,sg,cap in c.topology:
        z=int(node);p=int(parent)
        lower,upper=(-cap,cap) if p>=0 else (0.,0.)
        stack=stacks[z]; stack.sort()
        minimum=floor[z]
        if minimum<lower:
            if not trim(stack,lower-minimum,True,values):return None
            minimum=lower
        if minimum>upper+1.e-5:return None
        maximum=minimum+sum(w[3] for w in stack)
        if maximum>upper:
            trim(stack,maximum-upper,False,values)
        if p>=0:
            floor[p]+=minimum;stacks[p].extend(stack)
    return values

def apply(c,base,prices_to_test,global_budget):
    x=base[2]; dt=c.costs[0]
    cap=c.costs[12];root=int(c.topology[-1,0])
    buy,sell=c.costs[1],-c.costs[2]
    if abs(buy-sell)>EPS:return base,0
    f=base[4]
    th,nu=bands(c,x)
    result=x.copy();newflows=f.copy();market=base[5].copy()
    cost=base[0];changed=0
    links=np.zeros(len(c.st))
    for j,p,l,sg,cp in c.topology:
        if p<0:links[int(j)]+=cap
        else:links[int(j)]+=cp;links[int(p)]+=cp
    pick=[];current=[];native=[];fields=[]
    start_prices=np.array([c.st[0,TF],c.st[0,NK],-c.costs[4],-c.costs[6],buy])
    fees=[0.]
    for k in np.unique(start_prices[1:]-start_prices[0]):
        if k>EPS:fees.extend((k-1.e-6,k+1.e-6))
    for h in range(x.shape[2]):
        old=np.column_stack((x[T,:,h],x[N,:,h],x[SO,:,h],x[WI,:,h],-x[O,:,h],np.zeros(len(links))))
        old[root,5]=market[0,h]-market[1,h]
        # Fixed injection at the actual baseline rather than duplicate
        # storage, renewable-loss and demand-response balance definitions.
        realized=np.zeros(len(links))
        for j,p,l,sg,cp in c.topology:
            if p<0:continue
            val=sg*f[int(l),h]
            realized[int(j)]+=val;realized[int(p)]-=val
        fixed=realized-old.sum(1)
        lo=np.column_stack((th[0][:,h],nu[0][:,h],np.zeros(len(links)),np.zeros(len(links)),
                            -(x[O,:,h]+links+c.st[:,TC]+c.st[:,NC]+c.dyn[:,h,S]+c.dyn[:,h,W]+1.),
                            np.zeros(len(links))))
        hi=np.column_stack((th[1][:,h],nu[1][:,h],c.dyn[:,h,S],c.dyn[:,h,W],
                            np.zeros(len(links)),np.zeros(len(links))))
        lo[root,5]=-cap;hi[root,5]=cap
        assert np.all(old>=lo-1.e-5) and np.all(old<=hi+1.e-5)
        prices=np.column_stack((c.st[:,TF],c.st[:,NK],np.full(len(links),-c.costs[4]),
                                np.full(len(links),-c.costs[4]),np.full(len(links),-c.costs[6]),
                                np.full(len(links),buy)))
        old_obj=float(np.sum(prices*old))
        chosen=old;new_obj=old_obj
        cap_fossil=float(old[:,0].sum())
        assert np.ptp(prices[:,0])<=EPS and np.ptp(prices[:,1])<=EPS
        fields.append(fixed)
        native.append((old_obj,old))
        now=[]
        prev=None
        for co2_penalty in fees:
            weight=prices.copy();weight[:,0]+=co2_penalty
            ok,option=clear_compiled(c.topology,fixed,lo,hi,weight)
            if not ok:option=old
            f0=float(option[:,0].sum())
            val=float(np.sum(prices*option))
            now.append((f0,val,option))
            if prev is not None and prev[0]>cap_fossil+EPS and f0<cap_fossil-EPS:
                w=(cap_fossil-f0)/(prev[0]-f0)
                mix=w*prev[1]+(1.-w)*option
                valmix=float(np.sum(prices*mix))
                if valmix<new_obj-EPS:chosen=mix;new_obj=valmix
            prev=(f0,option)
            if f0<=cap_fossil+EPS and val<new_obj-EPS:
                chosen=option;new_obj=val
        pick.append((new_obj,chosen))
        current.append(now)
    if global_budget:
        # A common hourly merit price changes the day's aggregate fossil
        # resource use monotonically. Blend complete feasible schedules
        # at the crossing to exactly preserve the day-wide upper bound.
        capday=sum(w[1][:,0].sum() for w in native)
        worth=sum(w[0] for w in native);pick=native
        prev=None
        for i,k in enumerate(fees):
            hy=[menu[i] for menu in current]
            f=sum(w[0] for w in hy);val=sum(w[1] for w in hy)
            if prev is not None and prev[0]>capday+EPS and f<capday-EPS:
                w=(capday-f)/(prev[0]-f)
                vm=w*prev[1]+(1.-w)*val
                if vm<worth-EPS:
                    pick=[(w*x[1]+(1.-w)*y[1],w*x[2]+(1.-w)*y[2]) for x,y in zip(prev[2],hy)]
                    worth=vm
            if f<=capday+EPS and val<worth-EPS:
                pick=[(x[1],x[2]) for x in hy]
                worth=val
            prev=(f,val,hy)
    for h, ((new_obj,chosen),(old_obj,old),fixed) in enumerate(zip(pick,native,fields)):
        if chosen is old:continue
        z=fixed+chosen.sum(1)
        for k,p,l,sg,cp in c.topology:
            k,p,l=int(k),int(p),int(l)
            if p<0:
                assert abs(z[k])<1.e-5
                continue
            assert abs(z[k])<=cp+1.e-5
            newflows[l,h]=sg*z[k]
            z[p]+=z[k]
        result[T,:,h]=chosen[:,0];result[N,:,h]=chosen[:,1]
        result[SO,:,h]=chosen[:,2];result[SW,:,h]=c.dyn[:,h,S]-chosen[:,2]
        result[WI,:,h]=chosen[:,3];result[WW,:,h]=c.dyn[:,h,W]-chosen[:,3]
        result[O,:,h]=-chosen[:,4]
        trade=chosen[root,5]
        market[0,h]=max(0.,trade);market[1,h]=max(0.,-trade)
        market[2,h]=trade>EPS
        cost-=dt*(old_obj-new_obj);changed+=1
    return (cost,base[1],result,base[3],newflows,market),changed

def finish(c,p):
    supply=renewable_cover(p[2],p[4],c.topology)
    merit=(np.minimum(p[2][T],supply)*(c.st[:,TF,None]+max(0.,c.costs[4]))).sum(1)
    units=[int(k) for k in np.argsort(-merit,kind="stable") if merit[k]>EPS][:16]
    return correction(c,p,prepare(c,14),units,True)[0]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    ck=torch.load(opt.checkpoint,weights_only=True)
    torch.set_num_threads(1)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=a.d.get_models()
    cohort=json.loads(opt.cohort.read_bytes())["test"]
    protocol=dict(ids=[p["scenario_id"] for p in cohort],sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  prices=[0.,100.,500.,2000.])
    conf=opt.out/"protocol.json"
    if conf.exists():assert json.loads(conf.read_bytes())==protocol
    else:conf.write_text(json.dumps(protocol))
    rows=[]
    for i,it in enumerate(cohort):
        uid=it["scenario_id"];dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};ts={arm:[] for arm in ("base","hour","day")}
            for repeat in range(3):
                arms=("base","hour","day")
                j=(i+repeat)%3
                order=arms[j:]+arms[:j]
                for arm in order:
                    t=perf_counter()
                    data,c,p,*_=build(net,recipes,rank,ck,dict(file=it["path"],uuid=uid),[],CAP)
                    p=finish(c,p)
                    zz,h=(p,0) if arm=="base" else apply(c,p,protocol["prices"],arm=="day")
                    m=a.verify(data,c,zz)
                    ts[arm].append(perf_counter()-t)
                    row[arm]=dict(m,hours=h)
            for k,tm in ts.items():row[k]["seconds"]=median(tm[1:])
            assert row["hour"]["eur"]<=row["base"]["eur"]+1.e-5
            assert row["hour"]["direct_co2_t"]<=row["base"]["direct_co2_t"]+1.e-5
            assert abs(row["hour"]["ens"]-row["base"]["ens"])<1.e-7
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,round(row["hour"]["eur"]-row["base"]["eur"]),row["hour"]["hours"],flush=True)
    rep=dict(n=len(rows))
    for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports","hours"):
        v=np.array([r["day"][k]-r["hour"][k] for r in rows])
        rep[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                    lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
