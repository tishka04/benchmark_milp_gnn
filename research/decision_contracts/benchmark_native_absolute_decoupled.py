"""Test upstream thermal proposals against the complete storage-aware hybrid."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
from contextlib import contextmanager
from . import benchmark_native_joint_queue_salvage as e
from . import benchmark_native_service as service
from .benchmark_native_spill_tree import tree,graph_layer
from .benchmark_native_route_service_tree import route_service
from .benchmark_native_decoder import SL

a=e.a
CAP=e.CAP


from numba import njit
from .benchmark_native_decoder import (
    T,U,V,N,H,SO,SW,WI,WW,DS,DX,DB,DA,SL,C,B,Q,BM,HS,HQ,P,PD,PQ,PM,O,
    TC,TM,TR,TS,TD,TP,TU,TF,TK,NC,NM,NK,BP,BE,BI,BC,BR,BL,BH,
    PP,PE,PI,PC,PR,PL,PH,HC,HE,HI,DM,DR,D,S,W,R,I,L,limits,storage,
)
from .forensic_native_decoder_roundtrip import inverse


@njit
def decode_absolute(x,st,topo,blocks,params,dr_cost,prior,y):
    nz,nt=x.shape[:2]
    out=np.zeros((25,nz,nt))
    blocks_out=np.zeros_like(blocks)
    flow=np.zeros((nz-1,nt)); market=np.zeros((3,nt))
    dt, imp, exp, voll, ressp, hysp, ovsp, bec, bed, pec, ped, drm, marketcap=params
    bbound=np.empty((nz,nt,2)); pbound=np.empty_like(bbound)
    dfut=np.zeros((nz,nt))
    for j in range(nz):
        bbound[j]=limits(st[j],nt,dt,BP,BE,BR,BL,BH,bec,bed)
        pbound[j]=limits(st[j],nt,dt,PP,PE,PR,PL,PH,pec,ped)
        for k in range(nt-2,-1,-1):
            dfut[j,k]=dfut[j,k+1]+x[j,k+1,L]*drm
    events=np.zeros(nz)
    obj=0.; ue=0.
    for k in range(nt):
        other=np.zeros(nz)
        for i in range(nz):
            j,parent,line=int(topo[i,0]),int(topo[i,1]),int(topo[i,2])
            sign,cap=topo[i,3:]
            a=st[j]; w=x[j,k]; v=y[j,k]
            prevp=a[TP] if k==0 else out[T,j,k-1]
            prevu=a[TU] if k==0 else out[U,j,k-1]
            pt,ut=0.,0.
            if a[TC]>1e-6 and (prior[j,k]+v[0]>0 or (prevu>0 and prevp>a[TD]+1e-8)):
                lt=max(a[TM],prevp-a[TR]) if prevu>0 else a[TM]
                ht=min(a[TC],prevp+a[TR]) if prevu>0 else a[TS]
                pt=min(ht,max(lt,a[TC]*(.70+v[1]))); ut=1.
            out[T,j,k],out[U,j,k],out[V,j,k]=pt,ut,max(0.,ut-prevu)
            b0=a[BI] if k==0 else out[Q,j,k-1]
            cb,db,bs=storage(a,BP,BE,BR,bec,bed,b0,dt,v[2]*a[BP],bbound[j,k,0],bbound[j,k,1])
            out[C,j,k],out[B,j,k],out[Q,j,k],out[BM,j,k]=cb,db,bs,int(cb>0.)
            p0=a[PI] if k==0 else out[PQ,j,k-1]
            cp,dp,ps=storage(a,PP,PE,PR,pec,ped,p0,dt,v[3]*a[PP],pbound[j,k,0],pbound[j,k,1])
            out[P,j,k],out[PD,j,k],out[PQ,j,k],out[PM,j,k]=cp,dp,ps,int(cp>0.)
            # Keep each DR deferral below its ramp so it can turn off next period.
            backlog=0. if k==0 else out[DB,j,k-1]/dt
            drcap=min(w[L],a[DR],max(0.,dfut[j,k]-backlog),blocks[j,k].sum())
            shed=0.; rec=0.; dr_eur=0.
            if v[6]>0. and drcap>=.1 and events[j]<a[DM]:
                shed=max(.1,min(v[6]*w[L],drcap)); events[j]+=1
                remain=shed
                for b in range(len(dr_cost)):
                    q=min(remain,blocks[j,k,b]); blocks_out[j,k,b]=q
                    remain-=q; dr_eur+=q*dr_cost[b]
            else:
                rec=min(backlog,w[L]*drm,max(0.,backlog-dfut[j,k],-v[6]*w[L]*drm))
            out[DS,j,k],out[DX,j,k],out[DB,j,k],out[DA,j,k]=shed,rec,max(0.,dt*(backlog+shed-rec)),int(shed>0.)
            base=pt+w[R]+db-cb+dp-cp+shed-rec-w[D]+other[j]
            sol,wind=w[S],w[W]
            stock=(a[HI] if k==0 else out[HQ,j,k-1])+dt*w[I]
            rel=min(a[HC],stock/dt,v[5]*a[HC])
            rel=max(0.,rel); hspill=max(0.,(stock-dt*rel-a[HE])/dt) if a[HE]>1e-6 else 0.
            out[H,j,k],out[HS,j,k],out[HQ,j,k]=rel,hspill,max(0.,stock-dt*(rel+hspill)) if a[HE]>1e-6 else 0.
            nl,nh=a[NM],a[NC]
            if k>0:
                nl=max(nl,out[N,j,k-1]-.5*a[NC]); nh=min(nh,out[N,j,k-1]+.5*a[NC])
            pn=min(nh,max(nl,v[4]*a[NC]))
            out[N,j,k]=pn
            actual=base+rel+pn+sol+wind
            sent=max(-cap,min(cap,actual)); outside=actual-sent
            if line>=0:
                flow[line,k]=sign*sent
                other[parent]+=sent
            else:
                market[0,k]=max(0.,-sent); market[1,k]=max(0.,sent)
                market[2,k]=int(sent<0. and marketcap>1.e-6)
                obj+=market[0,k]*imp+market[1,k]*exp
            spill=min(max(0.,outside),sol+wind)
            frac=spill/max(1e-12,sol+wind)
            out[SO,j,k],out[SW,j,k],out[WI,j,k],out[WW,j,k]=sol*(1.-frac),sol*frac,wind*(1.-frac),wind*frac
            sl=max(0.,-outside); ov=max(0.,outside-sol-wind)
            out[SL,j,k],out[O,j,k]=sl,ov
            ue+=sl*dt
            obj+=a[TF]*pt+a[TK]*out[V,j,k]+a[NK]*pn+ressp*spill+hysp*hspill+ovsp*ov
            obj+=a[BC]*(cb+db)+a[PC]*(cp+dp)+dr_eur+voll*sl
    return obj,ue,out,blocks_out,flow,market

def absolute(c,anchor,y,z):
    # Interpret proposed increments only for the two targeted equipment types.
    w=inverse(c,anchor)+(z-y)
    for channel,take,power in ((4,N,NC),(5,H,HC)):
        scale=c.st[:,power,None]
        base=np.divide(anchor[2][take],scale,out=np.zeros_like(anchor[2][take]),where=scale>1.e-10)
        w[:,:,channel]=base+z[:,:,channel]-y[:,:,channel]
    return decode_absolute(c.dyn,c.st,c.topology,c.block,c.costs,c.dr_cost,c.commitment_prior,w)


@contextmanager
def ranked(mode):
    old=service.step
    examined=[0,0,0]
    if mode!="control":
        def step(c,y,p,edits,order,k,strict=False):
            topology=tree(c.topology)
            def adjusted(q):
                x,f=q[2].copy(),q[4].copy()
                moved=graph_layer(x,f,*topology,True)
                obj=q[0]-(c.costs[6]-c.costs[4])*moved*c.costs[0]
                return (obj,q[1],x,q[3],f,q[5])
            base=adjusted(p)
            chosen=(y,p)
            best=base[0]
            is_abs=mode=="absolute"
            if is_abs:
                equivalent=absolute(c,p,y,y)
                if abs(equivalent[0]-p[0])>=.001 or np.abs(equivalent[4]-p[4]).max()>=1.e-6:
                    is_abs=False
                    examined[2]+=1
            for i in order[:k]:
                z=service.apply(y,edits[i]);q=absolute(c,p,y,z) if is_abs else service.dispatch(c,z)
                score=adjusted(q)
                examined[0]+=1
                if service.safe(base,score,strict) and score[0]<best:
                    best=score[0]
                    chosen=(z,q)
            examined[1]+=int(chosen[0] is not y)
            # Convert the accepted plan back into compatible contextual
            # commands before handing it to the unchanged later stages.
            if is_abs and chosen[0] is not y:
                chosen=(inverse(c,chosen[1]),chosen[1])
            return chosen[0],chosen[1],min(k,len(order))
        service.step=step
    try:
        yield examined
    finally:
        service.step=old


def execute(net,recipes,rank,ck,r,arm):
    with ranked(arm) as exams:
        ans=e.execute(net,recipes,rank,ck,r,"salvage")
    return dict(ans,forecast_shutdown=exams[0],forecast_derate=exams[1],absolute_skipped=exams[2])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    records=json.loads(opt.cohort.read_bytes())["test"]
    ids=[r["scenario_id"] for r in records]
    assert len(set(ids))==len(ids)==24
    protocol=dict(ids=ids,script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget=CAP)
    fn=opt.out/"protocol.json"
    if fn.exists():assert json.loads(fn.read_bytes())==protocol
    else:fn.write_text(json.dumps(protocol))
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    arms=("control","recut","absolute")
    rows=[]
    for i,it in enumerate(records):
        uid=it["scenario_id"]
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            r=dict(file=it["path"],uuid=uid)
            row={};times={arm:[] for arm in arms}
            for h in range(3):
                j=(i+h)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter()
                    row[arm]=execute(net,recipes,rank,ck,r,arm)
                    times[arm].append(perf_counter()-t)
            for arm in arms:row[arm]["seconds"]=median(times[arm][1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["control"]["eur"]),row[k]["realized_moves"]) for k in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("recut","control"),("absolute","control"),("absolute","recut")):
        d=rep[arm+"_vs_"+base]={}
        d["same_plan"]=sum(r[arm]["plan"]==r[base]["plan"] for r in rows)
        d["same_menu"]=sum(r[arm]["actions"]==r[base]["actions"] for r in rows)
        for k in ("eur","ens","direct_co2_t","seconds","forecast_shutdown","forecast_derate","absolute_skipped"):
            x=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),total=float(x.sum()),
                      lower=int((x< -1.e-6).sum()),higher=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()