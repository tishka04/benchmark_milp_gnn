"""Compare top-eight and overlap-diverse early shortlists with two full replays."""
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

def programmed(c,b,weights=True):
    need,cap,shared=signals(c,b);x=b[2];n,h=need.shape
    fuel=c.st[:,TF];cost=c.st[:,TK];menu=[];features=[];scores=[]
    syst=need.sum(0)
    for w in (3,6,12):
        if w>h: continue
        stride=max(1,w//2)
        def win(y):
            return np.lib.stride_tricks.sliding_window_view(y,w,axis=1)[:,::stride,:]
        power=win(x[T]); ph=power.sum(2); active=win(x[U]).sum(2)
        j,v=np.nonzero((ph>1.e-6)&(active>=w*.5))
        if not len(j): continue
        start=v*stride
        a=power[j,v];u=win(need)[j,v]
        overlap=(np.maximum(0.,np.maximum(0.,np.stack((a,u),axis=-1) @ INTERSECTION_W.T) @ INTERSECTION_OUT) if weights else np.maximum(0.,np.minimum(a,u))).sum(1)
        e=ph[j,v];o=win(np.maximum(0.,x[O]))[j,v].sum(1)
        terms=(fuel[j]*e,o*c.costs[6],overlap*max(0.,c.costs[1]),cost[j])
        q=np.column_stack(terms) @ SCORE_WEIGHTS if weights else terms[0]+terms[1]-terms[2]-.5*terms[3]
        cols=(np.full(len(j),w/24.),start/24.,np.log1p(e),np.log1p(o),np.log1p(win(shared)[j,v].sum(1)),
            np.log1p(u.max(1)),np.log1p(u.sum(1)),np.log1p(win(x[SL])[j,v].sum(1)),np.log1p(fuel[j]),np.log1p(cost[j]),
            np.log1p(cap[j,0]),np.log1p(win(syst[None,:])[0,v].mean(1)),np.log1p(need.max(1)[j]),np.log1p(need.mean(1)[j]),
            np.arcsinh(q/10000.),active[j,v]/w)
        menu.extend(zip(j.tolist(),start.tolist(),(start+w).tolist()))
        features.append(np.column_stack(cols).astype(np.float32));scores.append(q)
    return menu,np.concatenate(features) if features else np.empty((0,N),dtype=np.float32),np.concatenate(scores) if scores else np.empty(0)


def diverse_indices(menu, ranked, cap):
    """Fill with nonoverlapping same-zone windows, then restore skipped rank."""
    kept, held = [], []
    for j in ranked:
        z,a,b=menu[j]
        if any(z==menu[k][0] and max(a,menu[k][1])<min(b,menu[k][2]) for k in kept):
            held.append(j)
        else:
            kept.append(j)
            if len(kept)==cap:
                break
    return np.asarray((kept+held)[:cap],dtype=np.int64)


@torch.inference_mode()
def select(arm,c,b,z,tr,m,mu,sd,selection):
    ref=correct(c,b,tr)
    menu,x,s=programmed(c,b,arm.startswith('programmed')) if arm.startswith(('programmed','batched')) else local(c,b)
    if arm in ("batched_learned","batched_learned_screen") and len(menu):s=m((torch.tensor(x)-mu)/sd).flatten().numpy()
    ranked=np.argsort(-s,kind="stable")
    order=diverse_indices(menu,ranked,BUDGET) if arm.endswith("_screen") else ranked[:BUDGET]
    candidates=[]
    for j in order:
        k,h0,h1=menu[j];v=z.copy();v[k,h0:h1,0]=-1.5
        raw=dispatch(c,v);q=correct(c,raw,tr)
        if q[0]<ref[0]-1.e-7 and safe(c,ref,q):
            candidates.append((raw,v,q[0],k,h0,h1))
    if selection in ("two","three") and candidates:
        by_early=min(range(len(candidates)),key=lambda i:candidates[i][2])
        ix=list(dict.fromkeys((by_early,0,1 if len(candidates)>1 else 0)))[:2]
        candidates=[candidates[i] for i in ix]
    return [(v[0],v[1]) for v in candidates],len(order),len({menu[j][0] for j in order}),len({(menu[j][0],h) for j in order for h in range(*menu[j][1:])})

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--cohort",type=Path,required=True);a.add_argument("--checkpoint",type=Path,required=True)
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
        bm,bx,bs=programmed(c,b,False)
        assert menu==bm and np.allclose(bx,x,rtol=0,atol=2.e-6)
        assert np.allclose(bs,score,rtol=0,atol=1.e-6)
        arms=("batched","batched_learned","batched_screen","batched_learned_screen")
        k=i % len(arms)
        for arm in ("base",)+arms[k:]+arms[:k]:
            ts=[]
            for _ in range(4):
                t=perf_counter();_,c1,b1,z1,tr1=base(net,r)
                ref=tail(c1,b1,z1,recipes,tr1);q=ref;accepted=False;num=0;zones=0;coverage=0
                if arm!="base":
                    chosen,num,zones,coverage=select(arm,c1,b1,z1,tr1,m,mu,sd,"two")
                    for raw,v in chosen:
                        candidate=tail(c1,raw,v,recipes,tr1)
                        if safe(c1,ref,candidate) and candidate[0]<q[0]-1.e-7:q=candidate;accepted=True
                ts.append(perf_counter()-t)
            rec[arm]=dict(metrics(c1,q,float(np.median(ts[1:]))),accepted=accepted,proposals=num,zones=zones,zone_hours=coverage,
                          on_hours=float(q[2][U].sum()),audit=audit_physical(d,q,model=builder))
        assert len({rec[a]["proposals"] for a in arms})==1
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(dst)
        print(i+1,[(k,round(rec[k]["eur"]-rec["base"]["eur"])) for k in arms],flush=True);rows.append(rec)
    rep=dict(n=len(rows),max_audit=max(r[k]["audit"] for r in rows for k in ("base",)+arms))
    for a,b in (("batched_screen","batched"),("batched_learned_screen","batched_learned"),
                ("batched_learned_screen","batched_screen"),("batched_learned","batched")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","on_hours","zones","zone_hours"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2));print(rep,flush=True)
if __name__=="__main__":main()
