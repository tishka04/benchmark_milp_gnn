"""Joint full-day fossil status and routed nuclear replacement on a signed tree."""
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from .benchmark_native_routed_nuclear_diversify import run as diverse
from time import perf_counter
import numpy as np
from numba import njit
import torch

from .benchmark_native_ramp_adjacent_pair_budget import a,build,CAP,finish,apply_bounded,prepare,room_path,send_path
from .benchmark_native_decoder import T,U,V,N,TM,TR,TS,TD,TP,TU,TF,TK,NC,NK,SL
EPS=1.e-7

from contextlib import contextmanager


from .benchmark_native_decoder import T,U,V,N,SO,SW,WI,WW,SL,O,HS,C,B,P,PD,TF,TK,NK,BC,PC,D
from src.operational_exit.physics import physical_cost
from .benchmark_native_decoder import as_plan

def masks(c,p):
    top=c.topology[:-1]
    ids=top[:,2].astype(int)
    use=np.abs(p[4][ids])/np.maximum(top[:,4,None],1.e-9)
    severity=np.mean(use>=.95,axis=1)
    cuts=np.flatnonzero(severity>=.25)
    cuts=cuts[np.argsort(-severity[cuts],kind="stable")[:max(1,len(c.st)//8)]]
    cut=set(cuts.tolist())
    group=np.arange(len(c.st))
    # Topology listed leaves to root. Labels from parents are already ready
    # when visiting in reverse.
    for i in range(len(top)-1,-1,-1):
        a,b=top[i,:2].astype(int)
        if i not in cut:group[a]=group[b]
    return group,top,cuts

def cost_by_zone(c,x,b):
    dt=c.costs[0]
    return (dt*(c.st[:,TF]*(x[T].sum(1))+c.st[:,NK]*x[N].sum(1)
           +c.costs[3]*x[SL].sum(1)+c.costs[4]*(x[SW]+x[WW]).sum(1)
           +c.costs[5]*x[HS].sum(1)+c.costs[6]*x[O].sum(1)
           +c.st[:,BC]*(x[C]+x[B]).sum(1)+c.st[:,PC]*(x[P]+x[PD]).sum(1)
           +np.sum(b*c.dr_cost,axis=(1,2)))+c.st[:,TK]*x[V].sum(1))

def trade(c,m):
    return c.costs[0]*(c.costs[1]*m[0].sum()+c.costs[2]*m[1].sum())

def repaired(c,p,q,top,cuts):
    x=q[2].copy()
    demand=np.zeros_like(x[SL])
    for i in cuts:
        k,v,l,sg,_=top[i]
        k,v,l=int(k),int(v),int(l)
        d=sg*(p[4][l]-q[4][l])
        demand[k]+=d
        demand[v]-=d
    # More ideal net export from a node requires more injection.
    d=np.maximum(demand,0.)
    v=np.minimum(d,x[O]);x[O]-=v;d-=v
    v=np.minimum(d,x[WW]);x[WW]-=v;x[WI]+=v;d-=v
    v=np.minimum(d,x[SW]);x[SW]-=v;x[SO]+=v;d-=v
    x[SL]+=d
    b=np.maximum(-demand,0.)
    v=np.minimum(b,x[SL]);x[SL]-=v;b-=v
    v=np.minimum(b,x[WI]);x[WI]-=v;x[WW]+=v;b-=v
    v=np.minimum(b,x[SO]);x[SO]-=v;x[SW]+=v;b-=v
    x[O]+=b
    return x

def splice(data,c,p,q):
    group,top,cuts=masks(c,p)
    if not len(cuts):return p,set(),0
    z=repaired(c,p,q,top,cuts)
    old=cost_by_zone(c,p[2],p[3])
    new=cost_by_zone(c,z,q[3])
    root=int(c.topology[-1,0])
    old[root]+=trade(c,p[5]);new[root]+=trade(c,q[5])
    x=p[2].copy();blocks=p[3].copy();f=p[4].copy();m=p[5].copy()
    chosen=set()
    for g in np.unique(group):
        yes=group==g
        if new[yes].sum()>=old[yes].sum()-1.e-6:continue
        if z[T,yes].sum()>p[2][T,yes].sum()+1.e-7:continue
        if np.any(z[SL,yes]>p[2][SL,yes]+1.e-8):continue
        if np.any(z[SL,yes]>c.dyn[yes,:,D]+1.e-7):continue
        chosen.add(g)
        x[:,yes]=z[:,yes];blocks[yes]=q[3][yes]
        if yes[root]:m[:]=q[5]
    for k,j,l,_,_ in top:
        k,j,l=int(k),int(j),int(l)
        if group[k]==group[j] and group[k] in chosen:f[l]=q[4][l]
    ans=(0.,c.costs[0]*float(x[SL].sum()),x,blocks,f,m)
    actual=sum(physical_cost(data,as_plan(ans)).values())
    ans=(actual,*ans[1:])
    return ans,chosen,len(cuts)



def compose(c,p,q,group,top,cuts,chosen,paired):
    root=int(c.topology[-1,0])
    x=p[2].copy();b=p[3].copy();f=p[4].copy()
    take=np.isin(group,list(chosen))
    x[:,take]=q[2][:,take];b[take]=q[3][take]
    demand=np.zeros_like(x[SL])
    for va,vb,ll,sg,_ in top:
        k,v,l=int(va),int(vb),int(ll)
        if take[k] and take[v] and (paired or group[k]==group[v]):
            f[l]=q[4][l]
        elif group[k]!=group[v]:
            d=sg*(p[4][l]-q[4][l])
            if take[k]:demand[k]+=d
            if take[v]:demand[v]-=d
    d=np.maximum(demand,0.)
    v=np.minimum(d,x[O]);x[O]-=v;d-=v
    v=np.minimum(d,x[WW]);x[WW]-=v;x[WI]+=v;d-=v
    v=np.minimum(d,x[SW]);x[SW]-=v;x[SO]+=v;d-=v
    x[SL]+=d
    h=np.maximum(-demand,0.)
    v=np.minimum(h,x[SL]);x[SL]-=v;h-=v
    v=np.minimum(h,x[WI]);x[WI]-=v;x[WW]+=v;h-=v
    v=np.minimum(h,x[SO]);x[SO]-=v;x[SW]+=v;h-=v
    x[O]+=h
    m=q[5] if take[root] else p[5]
    val=float(cost_by_zone(c,x,b).sum()+trade(c,m))
    ens=c.costs[0]*float(x[SL].sum())
    return (val,ens,x,b,f,m)

def connected(c,p,q,selected,incumbent,paired,budget):
    group,top,cuts=masks(c,p)
    if not len(cuts):return incumbent,len(selected),0
    before=cost_by_zone(c,p[2],p[3])
    after=cost_by_zone(c,q[2],q[3])
    local={g:float(np.sum((before-after)[group==g])) for g in np.unique(group)}
    adjacent=[(int(group[int(top[i,0])]),int(group[int(top[i,1])])) for i in cuts]
    menu=sorted(set(adjacent),key=lambda ab:(-local[ab[0]]-local[ab[1]],ab))[:budget]
    best=incumbent;kept=set(selected)
    for a0,b0 in menu:
        targets=kept|{a0,b0}
        z=compose(c,p,q,group,top,cuts,targets,paired)
        if z[0]>=best[0]-1.e-6:continue
        if not np.all(z[2][SL]<=best[2][SL]+1.e-8):continue
        if z[2][T].sum()>best[2][T].sum()+1.e-7:continue
        best=z;kept=targets
    return best,len(kept),len(menu)


def snapshots(net,recipes,rank,ck,r,arm,budget,depth):
    old=a.d.base
    use_early=False
    cache=[]
    calls=0
    def cached(net,r):
        nonlocal calls
        if not cache:cache.append(old(net,r))
        data,c,p,y,tr=cache[0]
        p=(p[0],p[1],*[array.copy() for array in p[2:]])
        if use_early:
            calls+=1
            p,_=apply_bounded(c,p,[0.,100.,500.,2000.])
        return data,c,p,y.copy(),tr
    def plan():
        data,c,p,*_=build(net,recipes,rank,ck,r,[],CAP)
        p=finish(c,p);p,_=apply_bounded(c,p,[0.,100.,500.,2000.])
        zz,info=diverse(c,p,"fill",prepare(c,depth),budget)
        return data,c,zz,info
    a.d.base=cached
    try:
        data,c,p,info=plan()
        raw=a.verify(data,c,p)
        if arm=="base":return dict(raw,**info,early=0,spliced=0,cuts=0,splice_reject=0)
        use_early=True
        d2,c2,q,info2=plan()
        alt=a.verify(d2,c2,q)
        hybrid=alt["eur"]+1.e-6<raw["eur"] and alt["direct_co2_t"]<=raw["direct_co2_t"]+1.e-7 and np.all(q[2][SL]<=p[2][SL]+1.e-8)
        result,details=(alt,info2) if hybrid else (raw,info)
        current=q if hybrid else p
        adopted=0;bad=0;pair_checks=0
        combined,chosen,cuts=splice(data,c,p,q)
        if chosen:
            try:
                candidate=a.verify(data,c,combined)
                valid=candidate["eur"]+1.e-6<result["eur"] and candidate["direct_co2_t"]<=result["direct_co2_t"]+1.e-7 and np.all(combined[2][SL]<=current[2][SL]+1.e-8)
                if valid:
                    result=candidate;current=combined;adopted=len(chosen)
                else:
                    chosen=set()
            except AssertionError:
                bad=1;chosen=set()
        if arm!="splice":
            both,count,pair_checks=connected(c,p,q,chosen,current,arm=="exchange",8)
            if both is not current:
                try:
                    candidate=a.verify(data,c,both)
                    if candidate["eur"]+1.e-6<result["eur"] and candidate["direct_co2_t"]<=result["direct_co2_t"]+1.e-7 and np.all(both[2][SL]<=current[2][SL]+1.e-8):
                        result=candidate;adopted=count
                except AssertionError:
                    bad=1
        return dict(result,**details,early=int(hybrid),spliced=adopted,cuts=cuts,splice_reject=bad,pair_checks=pair_checks)

    finally:
        a.d.base=old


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
    protocol=dict(ids=[p["scenario_id"] for p in cohort],sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget=8,depth=14)
    conf=opt.out/"protocol.json"
    if conf.exists():assert json.loads(conf.read_bytes())==protocol
    else:conf.write_text(json.dumps(protocol))
    rows=[]
    arms=("splice","fixed","exchange")
    for i,it in enumerate(cohort):
        uid=it["scenario_id"];dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};ts={arm:[] for arm in arms}
            for repeat in range(3):
                j=(i+repeat)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter()
                    measures=snapshots(net,recipes,rank,ck,dict(file=it["path"],uuid=uid),arm,protocol["budget"],protocol["depth"])

                    ts[arm].append(perf_counter()-t)
                    row[arm]=measures
            for k,tm in ts.items():row[k]["seconds"]=median(tm[1:])
            assert all(row[k]["eur"]<=row["splice"]["eur"]+1.e-5 for k in arms[1:])
            assert all(row[k]["direct_co2_t"]<=row["splice"]["direct_co2_t"]+1.e-5 for k in arms[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["splice"]["eur"]),row[k]["accepted"],row[k]["off"]) for k in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("fixed","splice"),("exchange","splice"),("exchange","fixed")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","mwh","checks","accepted","off","early","gross_exports","gross_imports","spliced","cuts","splice_reject","pair_checks"):
            v=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
