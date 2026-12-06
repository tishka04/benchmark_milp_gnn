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

def snapshots(net,recipes,rank,ck,r,arm,budget,depth):
    old=a.d.base
    use_early=False
    cache=[]
    calls=0
    early_trial=None
    def cached(net,r):
        nonlocal calls
        if not cache:cache.append(old(net,r))
        data,c,p,y,tr=cache[0]
        p=(p[0],p[1],*[array.copy() for array in p[2:]])
        if use_early:
            calls+=1
            p=early_trial if early_trial is not None else apply_bounded(c,p,[0.,100.,500.,2000.])[0]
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
        if arm=="base":return dict(raw,**info,early=0,trials=0)
        if arm=="gate":
            original=cache[0][2]
            early_trial,_=apply_bounded(c,original,[0.,100.,500.,2000.])
            # Frozen from a development-only scan; ordinary physical objective,
            # not a measured operating saving or an external solver label.
            if original[0]-early_trial[0]<40_000_000.:
                return dict(raw,**info,early=0,trials=0)
        else:
            early_trial=None

        use_early=True
        d2,c2,q,info2=plan()
        alt=a.verify(d2,c2,q)
        hybrid=alt["eur"]+1.e-6<raw["eur"] and alt["direct_co2_t"]<=raw["direct_co2_t"]+1.e-7 and np.all(q[2][SL]<=p[2][SL]+1.e-8)
        return dict(alt if hybrid else raw,**(info2 if hybrid else info),early=int(hybrid),trials=1)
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
    arms=("base","guarded","gate")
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
            assert all(row[k]["eur"]<=row["base"]["eur"]+1.e-5 for k in arms[1:])
            assert all(row[k]["direct_co2_t"]<=row["base"]["direct_co2_t"]+1.e-5 for k in arms[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["base"]["eur"]),row[k]["accepted"],row[k]["off"]) for k in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("guarded","base"),("gate","base"),("gate","guarded")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","mwh","checks","accepted","off","early","gross_exports","gross_imports","trials"):
            v=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
