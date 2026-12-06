"""Feed verified end-of-day surplus shutdown windows into upstream dispatch once."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch

from . import benchmark_native_clean_donor_cover_rank as d
m=d.m

def terminal_windows(base,q,limit=8):
    old=base[2][m.U]>.5;new=q[2][m.U]>.5
    rem=old&~new
    found=[]
    for k in range(len(rem)):
        bounds=np.flatnonzero(np.diff(np.r_[False,rem[k],False]))
        for l,h in zip(bounds[::2],bounds[1::2]):
            found.append((-float(base[2][m.T,k,l:h].sum()),k,int(l),int(h)))
    return [(k,l,h) for _,k,l,h in sorted(found)[:limit]]

def replay(net,recipes,rank,ck,r,windows):
    data,c,p,bm,actions,*_=m.build(net,recipes,rank,ck,r,windows,m.CAP)
    p=m.finish(c,p);p,_=m.apply_bounded(c,p,[0.,100.,500.,2000.])
    paths=m.prepare(c,14)
    p,_=m.run(c,p,"fill",paths,8)
    q,info=d.rerank(c,p,"cover",paths,8)
    return data,c,p,q,actions,info

def execute(net,recipes,rank,ck,r,arm):
    data,c,p,q,prev,info=replay(net,recipes,rank,ck,r,[])
    mv=m.a.verify(data,c,q)
    w=prev[:8] if arm=="early" else terminal_windows(p,q) if arm=="terminal" else []
    if not w:return dict(mv,tries=0,accepted=0,windows=0,raw_delta=0.)
    d2,c2,b,z,*_=replay(net,recipes,rank,ck,r,w)
    assert tuple(data.zones)==tuple(d2.zones)
    got=m.a.verify(d2,c2,z)
    accept=(got["eur"]<mv["eur"]-1.e-6 and got["direct_co2_t"]<=mv["direct_co2_t"]+1.e-6
            and np.all(z[2][m.SL]<=q[2][m.SL]+1.e-7))
    return dict(got if accept else mv,tries=1,accepted=int(accept),windows=len(w),raw_delta=got["eur"]-mv["eur"])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","cohort","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    m.clean_offers=d.offers_sparse
    cases=json.loads(opt.cohort.read_bytes())["test"]
    conf=opt.out/"protocol.json"
    frozen=json.dumps(dict(ids=[it["scenario_id"] for it in cases],
                           code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if conf.exists():assert conf.read_text()==frozen
    else:conf.write_text(frozen)
    rows=[];arms=("base","early","terminal")
    for i,it in enumerate(cases):
        dst=opt.out/(it["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};times={arm:[] for arm in arms}
            r=dict(file=it["path"],uuid=it["scenario_id"])
            for repeat in range(3):
                j=(i+repeat)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter();row[arm]=execute(net,recipes,rank,ck,r,arm)
                    times[arm].append(perf_counter()-t)
            for k,tm in times.items():row[k]["seconds"]=median(tm[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["base"]["eur"]),row[k]["windows"]) for k in arms[1:]],flush=True)
    ans=dict(n=len(rows))
    for arm,base in (("early","base"),("terminal","base"),("terminal","early")):
        sub=ans[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","tries","accepted","windows","raw_delta","gross_exports","gross_imports"):
            v=np.asarray([r[arm][k]-r[base][k] for r in rows])
            sub[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-8).sum()),higher=int((v>1.e-8).sum()))
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()