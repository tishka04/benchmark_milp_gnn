"""Native storage-backed thermal displacement and one-recipe timing ablation."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from .benchmark_native_coordinate import anchor, paths, apply
from .benchmark_native_coordinate_cohort import make
from .benchmark_native_decoder import SL, T, U
from .benchmark_native_service import audit_physical
from .benchmark_native_storage import ROOT, OUT as OLD, metrics, shift

OUT = ROOT / "native_carbon_v1"
KEYS = ("eur","eur_excl_ens","ens","direct_co2_t","seconds")

def freeze_cohort():
    old=json.loads((OLD/"cohort.json").read_bytes())
    all_old=old["dev"]+old["test"]
    m=make(exclude={r["scenario_id"] for r in all_old},namespace="native-carbon-v1:")
    m["dev"]=old["test"]
    (OUT/"cohort.json").write_text(json.dumps(m,indent=2),encoding="utf-8")

def dist(x):
    return dict(p50=float(np.quantile(x,.5)),p90=float(np.quantile(x,.9)))

def variant(c,q,route,adj,carbon):
    f,flow,s,k=shift(q[2],q[4],c.st,c.costs,route,adj,True,carbon)
    if carbon:
        assert np.array_equal(f[SL],q[2][SL]) and np.all(f[T]<=q[2][T]+1e-8)
    else:
        assert np.all(f[SL]<=q[2][SL]+1e-8) and np.array_equal(f[T],q[2][T])
    assert np.array_equal(f[U],q[2][U]) and s>=0.
    return (q[0]-s,f[SL].sum()*c.costs[0],f,q[3],flow,q[5]),int(k)

def evaluate(p,net,recipes,fast_id,audit,reverse=False):
    t0=perf_counter()
    d,c,_,b=anchor(net,Path(p["path"]))
    assert d.scenario_id==p["scenario_id"]
    route=paths(c)
    ids=[np.flatnonzero(route[:,1]==i) for i in range(len(c.st))]
    adj=np.full((len(ids),max(map(len,ids))),-1,dtype=np.int64)
    for i,ii in enumerate(ids):adj[i,:len(ii)]=ii
    shared=perf_counter()-t0
    results={}
    plans={}
    for i in (list(reversed(recipes)) if reverse else recipes):
        t0=perf_counter()
        q=apply(c,b,route,i)[0]
        rs=perf_counter()-t0
        plans[i]=(q,rs)
    best=min(recipes,key=lambda i:plans[i][0][0])
    pairs=[("two",best,sum(x[1] for x in plans.values()))]
    # Compare independently timed recipe evaluation, reusing an identical
    # read-only prefix and its measured latency in end-to-end times.
    pairs.extend((f"one_{i}",i,plans[i][1]) for i in recipes if fast_id is None or i==fast_id)
    for key,i,recipe_time in pairs:
        t0=perf_counter()
        service,moves=variant(c,plans[i][0],route,adj,False)
        service_time=perf_counter()-t0
        t0=perf_counter()
        co2,cmoves=variant(c,service,route,adj,True)
        co2_time=perf_counter()-t0
        if key=="two":
            results["control"]=dict(metrics(c,service,shared+recipe_time+service_time),moves=moves,
                                    audit=audit_physical(d,service) if audit else None)
        results[key]=dict(metrics(c,co2,shared+recipe_time+service_time+co2_time),
                          moves=cmoves,audit=audit_physical(d,co2) if audit else None)
        if key!="two":
            co=results.get("control")
            if co is not None:
                # Not an inference-time fallback: comparison of saved plans.
                results[key]["worse_zone_hours"]=int(np.count_nonzero(co2[2][SL]>control_q[2][SL]+1e-7))
        else:
            control_q=service
    return dict(p,**results)

def main():
    a=argparse.ArgumentParser()
    a.add_argument("phase",choices=("freeze","dev","test"))
    a.add_argument("--limit",type=int)
    args=a.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if not (OUT/"cohort.json").exists():freeze_cohort()
    if args.phase=="freeze":return
    torch.set_num_threads(1)
    cc=torch.load(ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cc["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cc["state"]);net.eval()
    recipes=torch.load(ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    c=json.loads((OUT/"cohort.json").read_bytes())
    rule=OUT/"frozen_variant.json"
    fast_id=json.loads(rule.read_bytes())["recipe"] if args.phase=="test" else None
    evaluate(c["dev"][0],net,recipes,fast_id,False)
    rows=[]
    use=c[args.phase][:args.limit]
    for j,p in enumerate(use):
        r=evaluate(p,net,recipes,fast_id,True,reverse=j%2==1)
        rows.append(r)
        print(j+1,p["scenario_id"],round(r["control"]["eur"]-r["two"]["eur"]),
              round(r["control"]["direct_co2_t"]-r["two"]["direct_co2_t"],2),flush=True)
    arms=[k for k in rows[0] if k in ("control","two") or k.startswith("one_")]
    def delta(k,arm):return [r[arm][k]-r["control"][k] for r in rows]
    out=dict(n=len(rows), arms={arm:{k:dist([r[arm][k] for r in rows]) for k in KEYS} for arm in arms},
             deltas={arm:{**{k:dist(delta(k,arm)) for k in KEYS},
                         "co2_wins":sum(x < -1e-7 for x in delta("direct_co2_t",arm)),
                         "ens_losses":sum(x > 1e-7 for x in delta("ens",arm)),
                         "zone_service_losses":sum(r[arm].get("worse_zone_hours",0)>0 for r in rows),
                         "cost_losses":sum(x > 1e-5 for x in delta("eur",arm)),
                         "max_violation":max(r[arm]["audit"] for r in rows)}
                    for arm in arms if arm!="control"})
    if args.phase=="dev" and not args.limit and not rule.exists():
        def key(i):
            arm=f"one_{i}"
            return (out["deltas"][arm]["zone_service_losses"],sum(delta("ens",arm)),sum(delta("eur",arm)),i)
        rule.write_text(json.dumps(dict(recipe=min(recipes,key=key),criterion="minimize cases with zone-hour service degradation, then total ENS and cost on dev only")),encoding="utf-8")
    (OUT/(args.phase+("_smoke" if args.limit else "")+".json")).write_text(json.dumps(dict(summary=out,rows=rows),indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2),flush=True)

if __name__=="__main__":main()
