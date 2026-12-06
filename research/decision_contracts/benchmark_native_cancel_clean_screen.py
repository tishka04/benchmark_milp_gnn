"""Cancel a storage cycle when clean supply can replace the discharge without raising exports."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_storage_cancel import reverse_room,thermal_room,room_path,send_path,WW,SW,WI,SO,C,B,Q,P,PD,PQ,BC,BR,PC,PR,T,U,TF,SL
from .benchmark_native_decoder import O,N,NK
from .benchmark_native_export_nuclear import nuclear_headroom
from .benchmark_native_anchor_credit_uprate import apply
from .benchmark_native_signal_portfolio import guard

@njit(cache=True)
def cancel_clean(q0,f0,st,par,rr,ix,prescreen):
    q,f=q0.copy(),f0.copy()
    dt,spill,over=par[0],par[4],par[6]
    gain=0.;moves=0;skips=0
    n,H=q[T].shape
    eps=.05
    for z in range(n):
        for kind in range(2):
            if kind==0:
                ch,dis,soc=C,B,Q
                cycle,ret=st[z,BC],st[z,BR]
                ec,ed=par[7],par[8]
            else:
                ch,dis,soc=P,PD,PQ
                cycle,ret=st[z,PC],st[z,PR]
                ec,ed=par[9],par[10]
            for late in range(1,H):
                if q[dis,z,late]<eps:continue
                if prescreen:
                    if not np.any(q[ch,z,:late]>=eps):
                        skips+=1
                        continue
                    threshold=eps*ec*ed*(ret**late if ret<=1. else ret)
                    possible=False
                    for ti in ix[z]:
                        if ti<0:break
                        lr=rr[ti];j=int(lr[0,0])
                        if room_path(f,lr,late)<threshold:continue
                        if max(q[WW,j,late],q[SW,j,late],q[O,j,late],nuclear_headroom(q,st,j,late))>=threshold:
                            possible=True
                            break
                    if not possible:
                        skips+=1
                        continue
                for early in range(late-1,-1,-1):
                    if q[dis,z,late]<eps:break
                    if q[ch,z,early]<eps:continue
                    ratio=ec*ed*ret**(late-early)
                    if ratio<=0.:continue
                    # Early less generation balances reduced storage load;
                    # later more renewable generation replaces reduced discharge.
                    for ai in ix[z]:
                        if ai<0 or q[ch,z,early]<eps or q[dis,z,late]<eps:break
                        er=rr[ai]; j=int(er[0,0])
                        for gc in (T,WI,SO):

                            available=thermal_room(q,st,j,early) if gc==T else q[gc,j,early]
                            if available<eps:continue
                            saved=st[j,TF] if gc==T else -spill

                            avail=min(q[ch,z,early],q[dis,z,late]/ratio,available,reverse_room(f,er,early))
                            for h in range(early,late):
                                avail=min(avail,q[soc,z,h]/(dt*ec*ret**(h-early)))
                            if avail<eps:continue
                            for ti in ix[z]:
                                if ti<0 or avail<eps:break
                                lr=rr[ti]; k=int(lr[0,0])
                                for sc in (WW,SW,O,N):
                                    replacement=nuclear_headroom(q,st,k,late) if sc==N else q[sc,k,late]
                                    per=cycle*(1+ratio)+saved+ratio*(-st[k,NK] if sc==N else over if sc==O else spill)
                                    if per<=0:continue
                                    amount=min(avail,replacement/ratio,room_path(f,lr,late)/ratio)
                                    if amount<eps:continue
                                    a=amount*ratio
                                    q[gc,j,early]-=amount
                                    if gc==WI:q[WW,j,early]+=amount
                                    if gc==SO:q[SW,j,early]+=amount
                                    q[sc,k,late]+=a if sc==N else -a
                                    if sc==WW:q[WI,k,late]+=a
                                    if sc==SW:q[SO,k,late]+=a
                                    q[ch,z,early]-=amount
                                    q[dis,z,late]-=a
                                    for h in range(early,late):
                                        q[soc,z,h]-=dt*ec*amount*ret**(h-early)
                                    send_path(f,er,early,-amount)
                                    send_path(f,lr,late,a)
                                    avail-=amount; moves+=1;gain+=dt*per*amount
                                    if avail<eps:break
    return q,f,gain,moves,skips



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    arms=("base","full","screen")
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            memo=b.PathCache()
            data,c,q=b.base_plan(net,recipes,rank,ck,r,memo)
            q=b.extend(c,q,14,memo)
            t,_,_=b.apply_tree(c,q,False)
            q,_,_=b.policy(c,q,memo(c,14),memo(c,4),"bridge",t)
            q=apply(c,q,"either")[0]
            paths=memo(c,4)
            model=b.d.build_uc_model(data)
            row=dict(r,base=b.validate(data,c,q,model,0.))
            times={m:[] for m in arms[1:]};plans={}
            for rep in range(5):
                for m in (arms[1:] if (i+rep)%2==0 else arms[:0:-1]):
                    t0=perf_counter()
                    x,f,g,k,s=cancel_clean(q[2],q[4],c.st,c.costs,*paths,m=="screen")
                    times[m].append(perf_counter()-t0)
                    plans[m]=((q[0]-g,q[1],x,q[3],f,q[5]),k,s)
            assert all(np.allclose(x,y,atol=1.e-8,rtol=0.) for x,y in zip(plans["full"][0],plans["screen"][0]))
            for label,(w,k,s) in plans.items():
                assert guard(c,q,w,True)
                assert np.array_equal(w[2][[U,SL]],q[2][[U,SL]])
                assert np.allclose(w[2][[Q,PQ],:,-1],q[2][[Q,PQ],:,-1],atol=1.e-8,rtol=0.)
                row[label]=dict(b.validate(data,c,w,model,median(times[label][1:])),moves=int(k),skips=int(s))
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(m,row[m]["moves"],round(row[m]["eur"]-row["base"]["eur"])) for m in arms[1:]],flush=True)
    summ=dict(n=len(rows),max_audit=max(r[m]["audit"] for r in rows for m in arms))
    for m,b0 in (("full","base"),("screen","base"),("screen","full")):
        rr=summ[m+"__"+b0]={}
        for k in ("eur","ens","direct_co2_t","seconds","cycle_mwh"):
            v=np.array([r[m][k]-r[b0][k] for r in rows])
            rr[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                       lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)

if __name__=="__main__":
    main()