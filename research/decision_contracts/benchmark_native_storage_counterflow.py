"""Cancel paired charge-discharge counterflows between co-located batteries and pumped storage."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from . import benchmark_native_shutdown_bridge_dr as shutdown
from .benchmark_native_dr_service import recover_service
from .benchmark_native_storage_export import shift_export
from .benchmark_native_storage_export_reverse import reverse_export
from .benchmark_native_commit_route import room_path, send_path
from .benchmark_native_route_service_tree import clipmin
from .benchmark_native_decoder import SL,T,U,O,WW,SW,WI,SO,C,B,Q,BM,P,PD,PQ,PM,BP,BE,BC,BR,PP,PE,PC,PR,DB,as_plan
from .benchmark_low_transfer import evaluate


@njit(cache=True)
def cancel_opposed(q0,f0,m0,st,par,rr,ix,root,programmed):
    q,f,m=q0.copy(),f0.copy(),m0.copy()
    dt,imp,exp,mkt=par[0],par[1],par[2],par[12]
    eps=.05
    total=0.
    gain=0.
    moves=0
    nt=q.shape[2]
    for ri in ix[root]:
        if ri<0:break
        to_market=rr[ri];z=int(to_market[0,0])
        if min(st[z,BE],st[z,PE],st[z,BP],st[z,PP])<eps:continue
        for direction in range(2):
            if direction==0:
                ac,ad,aq,ae,ar,ax=C,B,Q,BE,BR,BC
                bc,bd,bq,be,br,bx=P,PD,PQ,PE,PR,PC
                eac,ead,ebc,ebd=par[7],par[8],par[9],par[10]
            else:
                bc,bd,bq,be,br,bx=C,B,Q,BE,BR,BC
                ac,ad,aq,ae,ar,ax=P,PD,PQ,PE,PR,PC
                ebc,ebd,eac,ead=par[7],par[8],par[9],par[10]
            ra,rb=st[z,ar],st[z,br]
            if min(ra,rb,eac,ead,ebc,ebd)<=0.:continue
            for early in range(nt-1):
                if min(q[ac,z,early],q[bd,z,early])<eps:continue
                for late in range(early+1,nt):
                    qty=min(q[ac,z,early],q[bd,z,early])
                    if qty<eps:break
                    if min(q[ad,z,late],q[bc,z,late])<eps:continue
                    y=eac*ead*ra**(late-early)
                    w=rb**(late-early)/(ebc*ebd)
                    extra=w-y
                    if min(y,w)<1.e-12 or extra<0.:continue
                    other=min(q[ad,z,late]/y,q[bc,z,late]/w)
                    # Preserve both state intervals, maintaining each exact terminal state.
                    for h in range(early,late):
                        other=min(other,q[aq,z,h]/(dt*eac*ra**(h-early)),
                                  (st[z,be]-q[bq,z,h])*ebd/(dt*rb**(h-early)))
                    if extra>1.e-12:
                        if m[0,late]>1.e-9:
                            other=min(other,m[0,late]/extra)
                            per=imp
                        else:
                            other=min(other,(mkt-m[1,late])/extra)
                            per=-exp
                        other=min(other,room_path(f,to_market,late)/extra)
                    else:
                        per=0.
                    moved=clipmin(qty,max(0.,other),programmed)
                    per_eur=st[z,ax]*(1.+y)+st[z,bx]*(1.+w)+per*extra
                    if moved<eps or per_eur<=0.:continue
                    q[ac,z,early]-=moved;q[bd,z,early]-=moved
                    q[ad,z,late]-=moved*y;q[bc,z,late]-=moved*w
                    for h in range(early,late):
                        q[aq,z,h]-=dt*eac*moved*ra**(h-early)
                        q[bq,z,h]+=dt*moved*rb**(h-early)/ebd
                    v=moved*extra
                    if m[0,late]>1.e-9:
                        m[0,late]-=v
                    elif v>0.:
                        m[1,late]+=v;m[2,late]=0.
                    send_path(f,to_market,late,v)
                    total+=dt*v
                    gain+=dt*per_eur*moved
                    moves+=1
    return q,f,m,gain,total,moves




def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q=s.plan(net,recipes,rank,ck,r,"mixed");q,*_=s.apply(c,q,"cover",128)
        q,*_=shutdown.combined(c,q,64)
        q,*_=recover_service(c,q,8,True)
        builder=d.build_uc_model(data)
        root=int(c.topology[-1,0])
        assert c.topology[-1,1]<0
        rr,ix=s.prepare(c,8)
        rec=dict(r,base=dict(d.metrics(c,q,0.),audit=d.audit_physical(data,q,model=builder)))
        arms={}
        names=("refill","opposed","programmed")
        for arm in (names if i%2==0 else names[::-1]):
            ts=[]
            for _ in range(4):
                t=perf_counter()
                x,f,m,g,n=shift_export(q[2],q[4],q[5],c.st,c.costs,rr,ix,root)
                x,f,m,gg,_,nr=reverse_export(x,f,m,c.st,c.costs,rr,ix,root,False)
                g+=gg
                n+=nr
                sold=0.
                if arm!="refill":
                    x,f,m,gg,sold,nr=cancel_opposed(x,f,m,c.st,c.costs,rr,ix,root,arm=="programmed")
                    g+=gg
                    n+=nr
                ts.append(perf_counter()-t)
            assert np.array_equal(x[[SL,T,U]],q[2][[SL,T,U]]) and np.all(m[0]<=q[5][0]+1.e-8)
            assert np.array_equal(x[[Q,PQ,DB],:,-1],q[2][[Q,PQ,DB],:,-1])
            z=(q[0]-g,q[1],x,q[3],f,m)
            audit=evaluate(data,as_plan(z),model=builder)
            assert not audit["infeasibilities"] and np.isclose(audit["objective"],z[0],rtol=1.e-10,atol=1.e-5)
            rec[arm]=dict(d.metrics(c,z,float(np.median(ts[1:]))),surplus_mwh=sold,moves=n,
                          audit=d.audit_physical(data,z,model=builder))
            arms[arm]=z
        assert all(np.allclose(arms["opposed"][j],arms["programmed"][j],rtol=0.,atol=1.e-8) for j in (2,3,4,5))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        rows.append(rec)
        print(i+1,round(rec["opposed"]["surplus_mwh"],2),round(rec["opposed"]["eur"]-rec["refill"]["eur"]),flush=True)
    rep=dict(n=len(rows),max_audit=max(r[a]["audit"] for r in rows for a in ("base","refill","opposed","programmed")))
    for a,b in (("refill","base"),("opposed","base"),("opposed","refill"),("programmed","opposed")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","gross_exports"):
            z=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),
                                  wins=int((z< -1.e-6).sum()),losses=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)


if __name__=="__main__":
    main()

