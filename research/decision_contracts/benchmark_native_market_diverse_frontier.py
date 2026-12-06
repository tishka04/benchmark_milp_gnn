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

def run(c,p,arm,paths,budget):
    z,info=diverse(c,p,"fill",paths,budget)
    credit=float(p[2][T].sum()-z[2][T].sum())
    root=int(c.topology[-1,0])
    x,f,market=z[2],z[4],z[5]
    fraction={"base":0.,"quarter":.25,"half":.5,"most":.9}[arm]
    cap=max(0.,credit*fraction)
    best=(x,market,0.,0.)
    tries=0
    if cap>1.e-7 and abs(c.costs[1]+c.costs[2])<1.e-7:
        # Fixed small menu. Each candidate gets the same total reallocation ceiling.
        def step(state,mkt,method,power):
            if power<=1.e-7:return state,mkt,0.,0.
            if method=="start":
                y,v,g,_=root_trial(state,mkt,c.st,c.costs,root,power,False)
                return y,v,g,float(y[T,root].sum()-state[T,root].sum())
            return uprate(state,mkt,c.st,c.costs,root,power)
        for a,b,first in (("start",None,1.),("uprate",None,1.),
                          ("start","uprate",.5),("uprate","start",.5)):
            xx,mm,g,u=step(x,market,a,cap*first);tries+=1
            if b:
                xx,mm,h,v=step(xx,mm,b,cap-u);g+=h;u+=v;tries+=1
            if g>best[2]+1.e-7:best=(xx,mm,g,u)
    yy,mm,g,u=best
    info["credit"]=credit;info["used"]=u;info["trials"]=tries
    info["precredit_co2_fuel"]=float(p[2][T].sum())
    assert float(yy[T].sum())<=float(p[2][T].sum())+1.e-5
    return (z[0]-g,z[1],yy,z[3],f,mm),info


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
    arms=("base","quarter","half","most")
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
                    zz,info=run(c,p,arm,paths,protocol["budget"])
                    assert np.array_equal(zz[2][SL],p[2][SL])
                    m=a.verify(data,c,zz)
                    ts[arm].append(perf_counter()-t)
                    row[arm]=dict(m,**info)
            for k,tm in ts.items():row[k]["seconds"]=median(tm[1:])
            assert all(row[k]["eur"]<=row["base"]["eur"]+1.e-5 for k in arms[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["base"]["eur"]),row[k]["accepted"],row[k]["off"]) for k in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("quarter","base"),("half","base"),("most","base"),("most","quarter")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","mwh","checks","accepted","off","credit","used","trials","gross_exports","gross_imports"):
            v=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
