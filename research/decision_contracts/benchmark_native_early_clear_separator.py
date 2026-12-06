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
from .native_merit_stack_bracket_kernel import clear_bounded,bands
from .benchmark_native_decoder import NK,TF

def stage(c,p,arm):
    if arm=="coupled":
        return apply_bounded(c,p,[0.,100.,500.,2000.])[0],0
    x=p[2];f=p[4].copy()
    top=c.topology.copy()
    rows=top[:-1]
    ix=rows[:,2].astype(int)
    use=np.abs(f[ix])/np.maximum(rows[:,4,None],1.e-9)
    # The same separator is frozen throughout the day: stop locally rewriting
    # transactions on persistently tight ties, not only on individual hours.
    severity=np.mean(use>=.95,axis=1)
    cuts=np.flatnonzero(severity>=.25)
    cuts=cuts[np.argsort(-severity[cuts],kind="stable")[:max(1,len(c.st)//8)]]
    if not len(cuts):return p,0
    held=ix[cuts]
    f[held]=0.;top[cuts,4]=0.
    if np.ptp(c.st[:,TF])<=1.e-7:
        pool=np.unique(np.r_[c.st[:,NK],-c.costs[4],-c.costs[6],c.costs[1]]-c.st[0,TF])
        fees=[0.]
        for k in pool:
            if k>1.e-7:fees.extend((k-1.e-6,k+1.e-6))
    else:fees=[0.,100.,500.,2000.]
    th,nu=bands(c,x)
    z,ff,ex,dd,_=clear_bounded(c.dyn,c.st,top,c.costs,x,f,p[5],th[0],th[1],nu[0],nu[1],np.asarray(fees))
    assert np.max(np.abs(ff[held]))<1.e-5
    ff[held]=p[4][held]
    return (p[0]+dd,p[1],z,p[3],ff,ex),len(cuts)

@contextmanager
def early(arm):
    original=a.d.base
    observed=[0,0.,0]
    if arm!="base":
        def guided(net,r):
            data,c,p,y,tr=original(net,r)
            q,n=stage(c,p,arm)
            observed[0]+=int(q is not p)
            observed[1]+=float(p[0]-q[0])
            observed[2]+=n
            return data,c,q,y,tr
        a.d.base=guided
    try:
        yield observed
    finally:
        a.d.base=original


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
    arms=("base","segmented","coupled")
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
                    with early(arm) as seen:
                        data,c,p,*_=build(net,recipes,rank,ck,dict(file=it["path"],uuid=uid),[],CAP)
                    p=finish(c,p)
                    p,_=apply_bounded(c,p,[0.,100.,500.,2000.])
                    paths=prepare(c,protocol["depth"])
                    zz,info=diverse(c,p,"fill",paths,protocol["budget"])
                    info["early_calls"],info["early_eur"],info["cuts"]=seen
                    m=a.verify(data,c,zz)

                    ts[arm].append(perf_counter()-t)
                    row[arm]=dict(m,**info)
            for k,tm in ts.items():row[k]["seconds"]=median(tm[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["base"]["eur"]),row[k]["accepted"],row[k]["off"]) for k in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("segmented","base"),("coupled","base"),("segmented","coupled")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","mwh","checks","accepted","off","early_calls","early_eur","gross_exports","gross_imports","cuts"):
            v=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
