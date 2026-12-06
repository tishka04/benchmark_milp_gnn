"""Replay a ranked early local commitment through the unchanged full hybrid tail."""
from .benchmark_native_anticipation_local import local,model as rank_model,BUDGET
from .benchmark_native_anticipation import base,correct,safe,dispatch,ROOT,metrics,get_models,build_uc_model,audit_physical,T,U,TF,torch,np
from .benchmark_native_decoder import TM,SL
from .benchmark_native_thermal_trim import trim
from . import benchmark_native_weight_order as w
from .benchmark_native_storage_distill import apply as storage
from .benchmark_native_hydro_retime_distill import get,plan,move_screened
from .benchmark_native_residual_long_surplus import delay,prepare,sub
from .benchmark_native_spill_tree import static as old_static
from time import perf_counter
from pathlib import Path
import argparse,json,logging

def tail(c,b,z,recipes,tr):
    b,_=trim(c,z,b)
    p=w.p;r=w.r
    route=p.paths(c)
    ids=[np.flatnonzero(route[:,1]==i) for i in range(len(c.st))]
    incoming=np.full((len(ids),max(map(len,ids))),-1,dtype=np.int64)
    for i,k in enumerate(ids):
        order=np.argsort(np.where(route[k,2]<0,0,np.where(route[k,5]<0,1,2)),kind="stable")
        incoming[i,:len(k)]=k[order]
    b=min((p.redispatch(c,b,route,i)[0] for i in recipes),key=lambda q:q[0])
    b=p.variant(c,b,route,incoming,False)[0]
    b=p.variant(c,b,route,incoming,True)[0]
    q,f,m,_,_=p.hydro_move(b[2],b[4],c.st,c.costs,route,False)
    b=(b[0]-m,q[SL].sum()*c.costs[0],q,b[3],f,b[5])
    b=p.demand_move(c,b,route,incoming)[0]
    b,rr,ix,order=w.setup(c,b,route,incoming)
    b,_=w.execute(r.move,c,b,rr,ix,order)
    b,_=storage(c,b,rr,ix)
    q,f,blocks,g,_,_=move_screened(*get(c,b,rr),ix,True)
    b=plan(b,q,f,blocks,g)
    q,f,g,*_=delay(b[2],b[4],c.st,c.costs,rr,ix,False)
    rr,ix=prepare(c,14)
    score=(np.maximum(0.,q[T]-q[U]*c.st[:,TM,None])*c.st[:,TF,None]).ravel()
    order=np.argsort(-score,kind="stable")
    diff,*_=sub(q,f,c.st,c.costs,rr,ix,order[score[order]>1.e-8],1)
    return correct(c,(b[0]-g+diff,b[1],q,b[3],f,b[5]),tr)

from .benchmark_native_anticipation_local import N, signals, TF, TK, O, T, SL

# Fixed two-layer ReLU cell: [a,b] -> ReLU([a,a-b]) -> ReLU(h0-h1).
INTERSECTION_W=np.array([[1.,0.],[1.,-1.]])
INTERSECTION_OUT=np.array([1.,-1.])
SCORE_WEIGHTS=np.array([1.,1.,-1.,-.5])
for weight in (INTERSECTION_W,INTERSECTION_OUT,SCORE_WEIGHTS):
    weight.setflags(write=False)

def relu_intersection(a,b):
    return np.maximum(0.,np.maximum(0.,np.column_stack((a,b)) @ INTERSECTION_W.T) @ INTERSECTION_OUT)

def programmed(c,b):
    need,cap,shared=signals(c,b);x=b[2];n,h=need.shape
    fuel=c.st[:,TF];cost=c.st[:,TK]; raw=[]
    system=need.sum(0)
    for w in (3,6,12):
        if w>h: continue
        def win(y):
            return np.lib.stride_tricks.sliding_window_view(y,w,axis=1)[:,::max(1,w//2),:]
        thermal=win(x[T]); ph=thermal.sum(2); active=win(x[U]).sum(2); use=win(need)
        over=win(np.maximum(0.,x[O])).sum(2); safe=win(shared).sum(2)
        ud=win(x[SL]).sum(2); system_window=win(np.broadcast_to(system,(n,h))).mean(2)
        j,v=np.nonzero((ph>1.e-6)&(active>=w*.5))
        for k,r in zip(j,v):
            a=int(r)*max(1,w//2);z=a+w
            e=ph[k,r]; u=use[k,r]
            notcovered=relu_intersection(thermal[k,r],u).sum()
            coarsescore=np.array([fuel[k]*e,over[k,r]*c.costs[6],notcovered*max(0.,c.costs[1]),cost[k]]) @ SCORE_WEIGHTS
            vals=[w/24.,a/24.,np.log1p(e),np.log1p(over[k,r]),np.log1p(safe[k,r]),np.log1p(u.max()),
                  np.log1p(u.sum()),np.log1p(ud[k,r]),np.log1p(fuel[k]),np.log1p(cost[k]),
                  np.log1p(cap[k,0]),np.log1p(system_window[k,r]),np.log1p(need[k].max()),np.log1p(need[k].mean()),
                  np.arcsinh(coarsescore/10000.),active[k,r]/w]
            raw.append(((int(k),a,z),vals,coarsescore))
    return ([x[0] for x in raw],np.asarray([x[1] for x in raw],np.float32).reshape(-1,N),np.array([x[2] for x in raw]))

@torch.inference_mode()
def select(arm,c,b,z,tr,m,mu,sd,selection):
    ref=correct(c,b,tr)
    menu,x,s=programmed(c,b) if arm.startswith('programmed') else local(c,b)
    if arm in ("learned","programmed_learned") and len(menu):s=m((torch.tensor(x)-mu)/sd).flatten().numpy()
    order=np.argsort(-s,kind="stable")[:BUDGET]
    candidates=[]
    for j in order:
        k,h0,h1=menu[j];v=z.copy();v[k,h0:h1,0]=-1.5
        raw=dispatch(c,v);q=correct(c,raw,tr)
        if q[0]<ref[0]-1.e-7 and safe(c,ref,q):
            candidates.append((raw,v,q[0]))
    if selection=="two" and candidates:
        by_early=min(range(len(candidates)),key=lambda i:candidates[i][2])
        candidates=[candidates[i] for i in dict.fromkeys((by_early,0,1 if len(candidates)>1 else 0))][:2]
    return [(raw,v) for raw,v,_ in candidates],len(order)


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--cohort",type=Path,required=True);a.add_argument("--checkpoint",type=Path,required=True)
    a.add_argument("--selection", choices=("two","all"), default="two")
    opt=a.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1);net,recipes=get_models()
    r=torch.load(opt.checkpoint,weights_only=True);m=rank_model();m.load_state_dict(r["weights"]);m.eval()
    mu,sd=r["mu"],r["sd"];rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():rows.append(json.loads(dst.read_bytes()));continue
        d,c,b,z,tr=base(net,r)
        _,_,old,*_=old_static(net,recipes,r)
        old=correct(c,old,tr);chk=tail(c,b,z,recipes,tr)
        assert abs(old[0]-chk[0])<1.e-5
        assert all(np.allclose(old[j],chk[j],atol=1.e-8,rtol=0) for j in (2,3,4,5))
        rec=dict(r);builder=build_uc_model(d)
        menu,x,score=local(c,b)
        pm,px,ps=programmed(c,b)
        assert menu==pm and np.allclose(px,x,rtol=0,atol=2.e-6)
        assert np.allclose(ps,score,rtol=0,atol=1.e-6)
        arms=("base","physical","learned","programmed","programmed_learned")
        for arm in (arms if i%2==0 else arms[::-1]):
            ts=[]
            for _ in range(4):
                t=perf_counter();_,c1,b1,z1,tr1=base(net,r)
                ref=tail(c1,b1,z1,recipes,tr1);q=ref;accepted=False;num=0
                if arm!="base":
                    chosen,num=select(arm,c1,b1,z1,tr1,m,mu,sd,opt.selection)
                    for raw,v in chosen:
                        candidate=tail(c1,raw,v,recipes,tr1)
                        if safe(c1,ref,candidate) and candidate[0]<q[0]-1.e-7:q=candidate;accepted=True
                ts.append(perf_counter()-t)
            rec[arm]=dict(metrics(c1,q,float(np.median(ts[1:]))),accepted=accepted,proposals=num,
                          on_hours=float(q[2][U].sum()),audit=audit_physical(d,q,model=builder))
        assert rec["physical"]["proposals"]==rec["learned"]["proposals"]
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        print(i+1,[(k,round(rec[k]["eur"]-rec["base"]["eur"])) for k in ("physical","learned")],flush=True);rows.append(rec)
    rep=dict(n=len(rows),max_audit=max(r[k]["audit"] for r in rows for k in ("base","physical","learned","programmed","programmed_learned")))
    for a,b in (("physical","base"),("learned","base"),("learned","physical"),("programmed","physical"),("programmed_learned","learned")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","on_hours"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2));print(rep,flush=True)
if __name__=="__main__":main()
