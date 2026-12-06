"""Offline representation probe: encode existing audited hybrid plans and decode again.

Guided kernel differs from native decode only in the signed flow request.
The requests here come from a solver-free audited plan, not from inference.
"""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch

from .benchmark_native_decoder import (
    NAMES,as_plan,dispatch,limits,storage, D,S,W,R,I,L,
    TC,TM,TR,TS,TD,TP,TU,TF,TK,NC,NM,NK,BP,BE,BI,BC,BR,BL,BH,
    PP,PE,PI,PC,PR,PL,PH,HC,HE,HI,DM,DR,
    T,U,V,N,SO,SW,WI,WW,DS,DX,DB,DA,SL,C,B,Q,BM,H,HS,HQ,P,PD,PQ,PM,O,
)
from .benchmark_native_feedback_commit import build,a,CAP
from src.operational_exit.physics import PHYSICS,validate_dispatch


@njit
def decode_guided(x,st,topo,blocks,params,dr_cost,prior,y,edges,market_intent):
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
            rel=min(a[HC],stock/dt,max(0.,cap-base-sol-wind)+v[5]*a[HC])
            rel=max(0.,rel); hspill=max(0.,(stock-dt*rel-a[HE])/dt) if a[HE]>1e-6 else 0.
            out[H,j,k],out[HS,j,k],out[HQ,j,k]=rel,hspill,max(0.,stock-dt*(rel+hspill)) if a[HE]>1e-6 else 0.
            nl,nh=a[NM],a[NC]
            if k>0:
                nl=max(nl,out[N,j,k-1]-.5*a[NC]); nh=min(nh,out[N,j,k-1]+.5*a[NC])
            pn=min(nh,max(nl,min(a[NC],max(a[NM],cap-base-sol-wind-rel))+v[4]*a[NC]))
            out[N,j,k]=pn
            actual=base+rel+pn+sol+wind
            requested=sign*edges[line,k] if line>=0 else market_intent[k]
            sent=max(-cap,min(cap,requested)); outside=actual-sent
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


def inverse(c,z):
    x=z[2]
    n,nt=x[T].shape
    y=np.zeros((n,nt,7))
    y[:,:,0]=2*x[U]-1-c.commitment_prior
    def div(v,d):
        return np.divide(v,d,out=np.zeros_like(v),where=d>1.e-10)
    y[:,:,1]=div(x[T],c.st[:,TC,None])-.70
    y[:,:,2]=div(x[C]-x[B],c.st[:,BP,None])
    y[:,:,3]=div(x[P]-x[PD],c.st[:,PP,None])
    d=c.dyn; par=c.costs
    y[:,:,6]=np.where(x[DS]>1.e-10,div(x[DS],d[:,:,L]),-div(x[DX],d[:,:,L]*par[11]))
    incoming=np.zeros_like(x[T])
    cap=np.zeros(n)
    for k,p,i,sg,val in c.topology:
        k,p,i=int(k),int(p),int(i)
        cap[k]=val
        if p>=0:incoming[p]+=sg*z[4][i]
    base=x[T]+d[:,:,R]+x[B]-x[C]+x[PD]-x[P]+x[DS]-x[DX]-d[:,:,D]+incoming
    before_h=cap[:,None]-base-d[:,:,S]-d[:,:,W]
    y[:,:,5]=div(x[H]-np.maximum(0.,before_h),c.st[:,HC,None])
    nuclear_prior=np.clip(before_h-x[H],c.st[:,NM,None],c.st[:,NC,None])
    y[:,:,4]=div(x[N]-nuclear_prior,c.st[:,NC,None])
    return y


def eval_plan(data,c,z,truth,seconds):
    disp=dict(physics=PHYSICS,zones=data.zones,periods=data.periods,lines=list(data.lines),
              values={k:v.tolist() for k,v in as_plan(z).items()})
    audit=validate_dispatch(data,disp)
    x,q=z[2],truth[2]; dt=data.dt_hours
    return dict(valid=bool(audit["valid"]), violations=list(audit.get("violations",{})),
                cost=float(audit["cost"]), ens=float(x[SL].sum()*dt),direct_co2=float(a.d.metrics(c,z,0.)["direct_co2_t"]),
                time=seconds, mismatch=abs(float(audit["cost"])-z[0]),
                commitments=int(np.count_nonzero((x[U]>.5)!=(q[U]>.5))),
                worse_ens_cells=int(np.count_nonzero(x[SL]>q[SL]+1.e-8)),
                internal_flow_l1=float(np.abs(z[4]-truth[4]).sum()*dt),
                external_flow_l1=float(np.abs((z[5][1]-z[5][0])-(truth[5][1]-truth[5][0])).sum()*dt),
                asset_l1={NAMES[i]:float(np.abs(x[i]-q[i]).sum()*dt) for i in (T,N,C,B,P,PD,H,DS,DX,SL,O,SO,WI)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    rec=json.loads(opt.cohort.read_bytes())["test"]
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    rows=[]
    for i,it in enumerate(rec):
        uid=it["scenario_id"]
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            r=dict(file=it["path"],uuid=uid)
            data,c,truth,*_=build(net,recipes,rank,ck,r,[],CAP)
            row={"original":eval_plan(data,c,truth,truth,0.)}
            assert row["original"]["valid"]
            stats={k:[] for k in ("assets_only","guided")}
            outcomes={}
            for rep in range(5):
                for label in (("assets_only","guided") if (i+rep)%2==0 else ("guided","assets_only")):
                    t=perf_counter()
                    y=inverse(c,truth)
                    if label=="guided":
                        z=decode_guided(c.dyn,c.st,c.topology,c.block,c.costs,c.dr_cost,c.commitment_prior,y,
                                        truth[4],truth[5][1]-truth[5][0])
                    else:
                        z=dispatch(c,y)
                    stats[label].append(perf_counter()-t)
                    outcomes[label]=z
            for label in outcomes:row[label]=eval_plan(data,c,outcomes[label],truth,median(stats[label][1:]))
            if i==0:
                # A plan genuinely generated by the old decoder must be
                # reconstructible by this inverse, regardless of oracle tests.
                raw0=a.d.base(net,dict(path=it["path"],scenario_id=uid))[2]
                raw1=dispatch(c,inverse(c,raw0))
                chk=eval_plan(data,c,raw1,raw0,0.)
                assert chk["commitments"]==0 and chk["internal_flow_l1"]<1.e-5 and abs(raw1[0]-raw0[0])<.001,chk
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["ens"]-row["original"]["ens"],1),row[k]["valid"]) for k in ("assets_only","guided")],flush=True)
    ans=dict(n=len(rows))
    for k in ("assets_only","guided"):
        d=ans[k]=dict(valid=sum(r[k]["valid"] for r in rows),same_cost=sum(abs(r[k]["cost"]-r["original"]["cost"])<.001 for r in rows),
                      same_service=sum(r[k]["worse_ens_cells"]==0 and abs(r[k]["ens"]-r["original"]["ens"])<1.e-6 for r in rows))
        for m in ("cost","ens","direct_co2","time","mismatch","commitments","worse_ens_cells","internal_flow_l1","external_flow_l1"):
            x=np.array([r[k][m]-r["original"][m] for r in rows])
            d[m]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),max=float(np.max(x)))
        d["assets_median_l1"]={m:float(median(r[k]["asset_l1"][m] for r in rows)) for m in rows[0][k]["asset_l1"]}
        d["violations"]=sorted({v for r in rows for v in r[k]["violations"]})
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()