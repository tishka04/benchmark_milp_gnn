"""Compare exact online segments against finite power grid at matched unit budget."""
import argparse,hashlib,itertools,json,random
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
from . import benchmark_native_whole_day_clean_commitment as w
from .native_thermal_segment_schedule import segment
from .test_native_minimum_thermal_trajectory import valid

def enumeration():
    r=random.Random(871665);n=0
    for _ in range(500):
        h=4
        s=np.zeros(31);s[w.TM]=1;s[w.TR]=r.randint(1,4)
        s[w.TS]=r.randint(2,5);s[w.TD]=r.randint(2,5)
        s[w.TF]=r.randint(2,10);s[w.TK]=r.randint(0,20)
        s[w.TP]=r.randint(0,3);s[w.TU]=s[w.TP]>0
        # Construct a genuinely feasible binary/power reference first.
        p0=s[w.TP];old=[]
        for _ in range(h):
            opts=[p for p in range(6) if p==0 and p0<=s[w.TD]
                  or p>0 and (p<=s[w.TS] if p0==0 else abs(p-p0)<=s[w.TR])]
            p0=r.choice(opts);old.append(p0)
        old=np.asarray(old,float);u=(old>0).astype(float)
        spare=np.asarray([r.randint(0,5) for _ in range(h)],float)
        lo=np.maximum(0.,old-spare).astype(int);hi=old.astype(int)
        def cost(p,on):
            before=np.r_[s[w.TU],on[:-1]]
            starts=sum((on>.5)&(before<.5))
            return sum(p)*s[w.TF]+starts*s[w.TK]
        ex=[]
        for seq in itertools.product(*(range(a,b+1) for a,b in zip(lo,hi))):
            mask=np.asarray(seq)>0
            if valid(seq,mask,lo,hi,s):ex.append(cost(seq,mask))
        assert ex
        for fixed in (False,True):
            x,on=segment(old,u,spare,s,1.,fixed)
            assert valid(x,on,lo,hi,s)
            assert cost(x,on)==min(ex),(old,spare,s,x,on,min(ex),cost(x,on))
        n+=1
    print(f"{n} exact weighted schedules matched exhaustive enumeration.",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    enumeration()
    opt.out.mkdir(exist_ok=True,parents=True)
    ck=torch.load(opt.checkpoint,weights_only=True)
    torch.set_num_threads(1)
    rank=w.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=w.a.d.get_models()
    cohort=json.loads(opt.cohort.read_bytes())["test"]
    assert len({r["scenario_id"] for r in cohort})==24
    protocol=dict(ids=[r["scenario_id"] for r in cohort],budget=16,
                  source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    fn=opt.out/"protocol.json"
    if fn.exists():assert json.loads(fn.read_bytes())==protocol
    else:fn.write_text(json.dumps(protocol))
    old=w.trajectory
    arms=("grid","exact","fixed")
    rows=[]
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
                    w.trajectory=(old if arm=="grid" else
                                  lambda p,u,s,c,d,_:segment(p,u,s,c,d,arm=="fixed"))
                    try:
                        ans=w.run(net,recipes,rank,ck,dict(file=r["path"],uuid=uid),"discrete",16)
                    finally:
                        w.trajectory=old
                    ts[arm].append(perf_counter()-t)
                    row[arm]=ans
            for arm,tt in ts.items():row[arm]["seconds"]=median(tt[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["grid"]["eur"])) for k in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("exact","grid"),("fixed","exact")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","probed","off_hours"):
            vals=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(vals)),p90=float(np.quantile(vals,.9)),total=float(vals.sum()),
                      lower=int(sum(vals< -1.e-6)),higher=int(sum(vals>1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
