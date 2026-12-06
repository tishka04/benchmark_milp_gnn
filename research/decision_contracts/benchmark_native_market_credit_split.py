"""Joint full-day fossil status and routed nuclear replacement on a signed tree."""
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch

from .benchmark_native_ramp_adjacent_pair_budget import a,build,CAP,finish,apply_bounded,prepare,room_path,send_path
from .benchmark_native_decoder import T,U,V,N,TM,TR,TS,TD,TP,TU,TF,TK,NC,NK,SL
EPS=1.e-7


from .benchmark_native_routed_nuclear_diversify import run as diverse
from .benchmark_native_anchor_carbon_swap import root_trial
from .benchmark_native_anchor_credit_uprate import uprate
from .benchmark_native_anchor_tree_credit import route_credit

def run(c,p,arm,paths,budget):
    if arm=="old":
        return p,dict(credit=0.,used=0.,trials=0,accepted=0,off=0)
    root=int(c.topology[-1,0])
    x,f,credit_gain,credit=route_credit(p[2],p[4],c.topology,c.st,c.costs)
    q=(p[0]-credit_gain,p[1],x,p[3],f,p[5])
    if not np.isclose(c.costs[1],-c.costs[2],atol=1.e-9,rtol=0.):
        return q,dict(credit=credit,used=0.,trials=0,accepted=0,off=0)
    remaining=.9*credit
    if remaining<=1.e-7 or arm=="credit":
        return q,dict(credit=credit,used=0.,trials=0,accepted=0,off=0)
    def step(state,market,method,energy):
        if energy<=1.e-7:return state,market,0.,0.
        if method=="start":
            yy,mm,value,_=root_trial(state,market,c.st,c.costs,root,energy,False)
            return yy,mm,value,float((yy[T,root]-state[T,root]).sum())
        return uprate(state,market,c.st,c.costs,root,energy)
    def record():
        y=x; m=p[5];v=0.;used=0.
        return y,m,v,used
    best=record();num=0
    windows=[("start",None,1.),("uprate",None,1.)]
    if arm=="split":
        windows += [(a,b,factor) for a,b in (("start","uprate"),("uprate","start"),("start","start"))
                    for factor in (.25,.5,.75,1.)]
    for a0,b0,share in windows:
        y0,m0,gain,n=step(x,p[5],a0,remaining*share)
        num+=1
        if b0:
            y1,m1,added,fuel=step(y0,m0,b0,remaining-n)
            num+=1
            y0,m0,gain,n=y1,m1,gain+added,n+fuel
        if gain>best[2]+1.e-7:best=(y0,m0,gain,n)
    y,m,g,u=best
    assert u<=remaining+1.e-6
    ans=(q[0]-g,q[1],y,q[3],f,m)
    return ans,dict(credit=float(credit),used=float(u),trials=num,accepted=int(g>1.e-7),off=0)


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
    arms=("old","credit","either","split")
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
                    data,c,p,*_=build(net,recipes,rank,ck,dict(file=it["path"],uuid=uid),[],CAP)
                    p=finish(c,p)
                    p,_=apply_bounded(c,p,[0.,100.,500.,2000.])
                    paths=prepare(c,protocol["depth"])
                    p,_=diverse(c,p,"fill",paths,protocol["budget"])
                    zz,info=run(c,p,arm,paths,protocol["budget"])
                    assert np.array_equal(zz[2][SL],p[2][SL])
                    m=a.verify(data,c,zz)
                    ts[arm].append(perf_counter()-t)
                    row[arm]=dict(m,**info)
            for k,tm in ts.items():row[k]["seconds"]=median(tm[1:])
            assert all(row[k]["eur"]<=row["old"]["eur"]+1.e-5 for k in arms[1:])
            assert all(row[k]["direct_co2_t"]<=row["old"]["direct_co2_t"]+1.e-5 for k in arms[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["old"]["eur"]),row[k]["accepted"],row[k]["off"]) for k in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("credit","old"),("either","old"),("split","old"),("split","either")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","credit","used","trials","accepted","gross_exports","gross_imports"):
            v=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
