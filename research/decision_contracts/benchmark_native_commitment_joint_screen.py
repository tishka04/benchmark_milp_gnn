"""Compare energy-only and joint energy-carbon search at the same candidate ceiling."""
import argparse,hashlib,json
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch

from .benchmark_native_feedback_commit import build,a,CAP
from .benchmark_native_forecast_clean_commit import propose
from .forensic_native_commitment_tree_screen import unit_upper
from .forensic_native_commitment_energy_screen import energy_screen
from .forensic_native_commitment_carbon_screen import forced_fuel
from .benchmark_native_decoder import TM
from src.milp.defaults import THERMAL
from .benchmark_native_decoder import T,U,TC,TF,SL
from .benchmark_native_whole_day_clean_commitment import correction,renewable_cover,prepare
from .benchmark_native_stacked_early_anchor_guard import dominates

EPS=1.e-6

def fix(c,q,qnew,y,z,individual_service,enabled,co2_cap):
    h=qnew[2][U].shape[1]
    capacity=c.st[:,TC]
    parents=np.full(len(capacity),-1)
    for k,i,*_ in c.topology:parents[int(k)]=int(i)
    attempts=0.;units=0;z=z.copy()
    def metrics(p):
        u=p[2][U]
        maxpt,_=unit_upper(c.st,u)
        cnt,amount,l,r,z_bad=energy_screen(c.dyn,c.st,c.costs,c.topology,maxpt,individual_service)
        carbon=forced_fuel(c.dyn,c.st,c.costs,c.topology,u,individual_service)[0]*THERMAL.emission_rate_t_per_mwh
        return float(amount),l,r,z_bad,max(0.,carbon-co2_cap)
    stat=metrics(qnew);first=stat[0]
    def order(v):
        carbon_mwh=v[4]/THERMAL.emission_rate_t_per_mwh
        return (v[0]+carbon_mwh if enabled else v[0],)
    for i in range(3):
        amount,l,r,z_bad,co2=stat
        affected=(q[2][U]>.5)&(qnew[2][U]<.5)
        score=affected[:,max(0,l-1):min(h,r+2)].sum(1)*capacity
        eligible=np.zeros(len(parents),bool)
        for k in np.flatnonzero(score>EPS):
            j=k
            while j>=0 and j!=z_bad:
                j=parents[j]
            eligible[k]=(j==z_bad)
        score[~eligible]=0.
        proposals=[]
        for k in np.argsort(-score,kind="stable")[:2]:
            if score[k]<=EPS:continue
            v=z.copy();v[k,:,:2]=y[k,:,:2]
            proposals.append(v)
        spare=renewable_cover(qnew[2],qnew[4],c.topology)
        actual=qnew[2][T]
        easy=(qnew[2][U]>.5)&(spare>=actual+EPS)&(actual>EPS)
        easy&=(np.c_[easy[:,0],easy[:,:-1]]|np.c_[easy[:,1:],easy[:,-1]])
        value=(easy*np.maximum(actual,c.st[:,TM,None])).sum(1)
        for k in np.argsort(-value,kind="stable")[:2]:
            if value[k]<=EPS:continue
            v=z.copy();v[k,easy[k],0]=-2.
            proposals.append(v)
        chosen=None;before=order(stat);best=before
        for v in proposals:
            pp=a.d.dispatch(c,v);st=metrics(pp);attempts+=1
            rkey=order(st)
            if rkey[0]<best[0]-EPS:
                best=rkey;chosen=(pp,v,st)
        if chosen is None:break
        qnew,z,stat=chosen
        units+=1
    return qnew,z,dict(early_bad=first,post_bad=stat[0],post_co2=stat[4],detections=attempts,restored_units=units)

@contextmanager
def install(mode,base,co2_cap):
    old=a.d.base
    trace={}
    def inject(net,r):
        data,c,q,y,tr=old(net,r)
        z,*_=propose(c,q,y,"clean")
        q2=a.d.dispatch(c,z)
        q2,z,record=fix(c,q,q2,y,z,base[2][SL],mode=="joint",co2_cap)
        trace.update(record)
        return data,c,q2,z,tr
    a.d.base=inject
    try:
        yield trace
    finally:
        a.d.base=old

def finish(c,p):
    supply=renewable_cover(p[2],p[4],c.topology)
    merit=(np.minimum(p[2][T],supply)*(c.st[:,TF,None]+max(0.,c.costs[4]))).sum(1)
    units=[int(k) for k in np.argsort(-merit,kind="stable") if merit[k]>EPS][:16]
    return correction(c,p,prepare(c,14),units,True)[0]

def run(net,recipes,rank,ck,r,arm):
    data,c,base,bm,*_=build(net,recipes,rank,ck,r,[],CAP)
    base=finish(c,base)
    bm=a.verify(data,c,base)
    if arm=="base":
        m=bm
        return dict(m,raw_eur=m["eur"],raw_ens=m["ens"],raw_co2=m["direct_co2_t"],
                    early_bad=0.,post_bad=0.,post_co2=0.,detections=0.,restored_units=0,accepted=0)
    with install(arm,base,bm["direct_co2_t"]) as trace:
        _,_,q,m,*_=build(net,recipes,rank,ck,r,[],CAP)
    q=finish(c,q)
    m=audit=a.verify(data,c,q)
    raw=dict(raw_eur=audit["eur"],raw_ens=audit["ens"],raw_co2=audit["direct_co2_t"])
    accept=dominates(q,m,base,bm) and m["eur"]<bm["eur"]-EPS
    if not accept:audit=bm
    return dict(audit,**trace,**raw,accepted=int(accept))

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
    protocol=dict(ids=[r["scenario_id"] for r in cohort],budget=CAP,
                  source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    fn=opt.out/"protocol.json"
    if fn.exists():assert json.loads(fn.read_bytes())==protocol
    else:fn.write_text(json.dumps(protocol))
    rows=[]
    arms=("base","energy","joint")
    for i,r in enumerate(cohort):
        uid=r["scenario_id"]
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};ts={arm:[] for arm in arms}
            for repeat in range(3):
                j=(i+repeat)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter()
                    row[arm]=run(net,recipes,rank,ck,dict(file=r["path"],uuid=uid),arm)
                    ts[arm].append(perf_counter()-t)
            for arm,tt in ts.items():row[arm]["seconds"]=median(tt[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["raw_eur"]-row["base"]["eur"]),row[k]["restored_units"],row[k]["accepted"]) for k in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("joint","energy"),("joint","base"),("energy","base")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","raw_eur","raw_ens","raw_co2","post_bad","post_co2","detections","restored_units","accepted"):
            vals=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(vals)),p90=float(np.quantile(vals,.9)),total=float(vals.sum()),
                      lower=int(sum(vals< -1.e-6)),higher=int(sum(vals>1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
