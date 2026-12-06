"""Full-physics clean-first advisory dispatch before fossil commitments."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from contextlib import contextmanager

import numpy as np
import torch

from . import benchmark_native_coverage_echo as e
from .benchmark_native_route_service_tree import route_service
from .benchmark_native_decoder import TC

m=e.m

def propose(c,q,y,mode):
    root=int(c.topology[-1,0])
    cap=c.st[:,TC,None]
    old=q[2][m.T]
    on=q[2][m.U]>.5
    admissible=(cap>1.e-6)&on
    admissible[root]=False
    advisory=y.copy()
    # Do not suppress a physically forced run: dispatch still implements its ramps.
    advisory[:,:,0]=np.where(admissible,-c.commitment_prior-1.,advisory[:,:,0])
    advisory[:,:,1]=np.where(admissible,c.st[:,m.TM,None]/np.maximum(cap,1.e-6)-.70,advisory[:,:,1])
    v=m.a.d.dispatch(c,advisory)
    remaining,_,_,covered=route_service(v[2],v[4],c.topology,c.costs,False)
    need=np.maximum(0.,remaining[m.SL]+v[2][m.T])
    # Never choose changes solely because a market-priced root was suppressed.
    # Preserve well-supported off runs, but retain an uncertainty margin elsewhere.
    spare=(need<=1.e-6)&admissible
    stable=spare & np.c_[spare[:,0],spare[:,:-1]] & np.c_[spare[:,1:],spare[:,-1]]
    z=y.copy()
    z[:,:,0]=np.where(stable,-c.commitment_prior-1.,z[:,:,0])
    nderate=0
    if mode=="derate":
        target=np.minimum(old,np.maximum(c.st[:,m.TM,None],need+.12*cap))
        choose=admissible&~stable&(target<old-1.e-6)
        z[:,:,1]=np.where(choose,target/np.maximum(cap,1.e-6)-.70,z[:,:,1])
        nderate=int(choose.sum())
    return z,int(stable.sum()),nderate,float(covered)

@contextmanager
def install(mode):
    raw=m.a.d.base
    stats=[0,0,0.]
    if mode!="base":
        def inject(net,r):
            data,c,q,y,tr=raw(net,r)
            z,k,w,v=propose(c,q,y,mode)
            stats[:]=[k,w,v]
            if k or w:q=m.a.d.dispatch(c,z)
            return data,c,q,z,tr
        m.a.d.base=inject
    try:yield stats
    finally:m.a.d.base=raw

def go(net,recipes,rank,ck,r,arm):
    with install("base"):
        data,c,p,q,acts,info=e.replay(net,recipes,rank,ck,r,[])
    mv=m.a.verify(data,c,q)
    if arm=="base":return dict(mv,edited=0,derated=0,accepted=0,raw_delta=0.)
    with install(arm) as edits:
        b,cc,p2,z,_,_=e.replay(net,recipes,rank,ck,r,[])
    assert tuple(data.zones)==tuple(b.zones)
    got=m.a.verify(b,cc,z)
    accept=(got["eur"]<mv["eur"]-1.e-6 and got["direct_co2_t"]<=mv["direct_co2_t"]+1.e-6
            and np.all(z[2][m.SL]<=q[2][m.SL]+1.e-7))
    return dict(got if accept else mv,edited=edits[0],derated=edits[1],advisory_mwh=edits[2],
                accepted=int(accept),raw_delta=got["eur"]-mv["eur"],raw_ens=got["ens"]-mv["ens"],
                raw_co2=got["direct_co2_t"]-mv["direct_co2_t"])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","cohort","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    m.clean_offers=e.d.offers_sparse
    cases=json.loads(opt.cohort.read_bytes())["test"]
    conf=opt.out/"protocol.json"
    frozen=json.dumps(dict(ids=[it["scenario_id"] for it in cases],
                           code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if conf.exists():assert conf.read_text()==frozen
    else:conf.write_text(frozen)
    rows=[];arms=("base","off","derate")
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
                    t=perf_counter();row[arm]=go(net,recipes,rank,ck,r,arm)
                    times[arm].append(perf_counter()-t)
            for k,tm in times.items():row[k]["seconds"]=median(tm[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["base"]["eur"]),row[k]["edited"]) for k in arms[1:]],flush=True)
    ans=dict(n=len(rows))
    for arm,base in (("off","base"),("derate","base"),("derate","off")):
        sub=ans[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","edited","derated","accepted","raw_delta","gross_exports","gross_imports"):
            v=np.asarray([r[arm][k]-r[base][k] for r in rows])
            sub[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-8).sum()),higher=int((v>1.e-8).sum()))
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()