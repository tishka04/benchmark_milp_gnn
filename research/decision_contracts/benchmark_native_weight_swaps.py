"""Counterfactual edit swaps, only on the already exposed native development split."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from . import benchmark_native_weight_order as w
from .benchmark_native_weight_programmed import execute,fixed_move
from . import benchmark_native_commit_prune as p
from . import benchmark_native_fixed_substitution as r

def footprint(q,routes,ix,k,h):
    sources,edges=set(),set()
    for i in ix[k]:
        if i<0:break
        path=routes[i]
        j=int(path[0,0])
        if q[r.O,j,h]+q[r.WW,j,h]+q[r.SW,j,h]<=1.e-8:continue
        sources.add(j)
        edges.update(int(x[0]) for x in path[1:] if x[0]>=0)
    return sources,edges

def check(net,recipes,row):
    d,c,plan,routes,ix,base_order=w.pipeline(net,recipes,row)
    _,menu=w.menus(c,plan,routes,ix,base_order)
    order=menu[3]
    q0,base=execute(fixed_move,c,plan,routes,ix,order)
    before=p.metrics(c,q0,0.)
    horizon=q0[2].shape[2]
    # Same complete permutation and budget except for one adjacent pair.
    pools={"shared_supply_or_edge":[],"neighbor_ramp":[],"control_far_hours":[]}
    end=min(len(order)-1,base["targets"]+8)
    for i in range(end):
        a,b=order[i:i+2]
        k,h=divmod(a,horizon);j,g=divmod(b,horizon)
        if k==j and abs(h-g)==1:
            pools["neighbor_ramp"].append(i)
        elif h==g:
            sa,ea=footprint(plan[2],routes,ix,k,h)
            sb,eb=footprint(plan[2],routes,ix,j,g)
            if sa&sb or ea&eb:pools["shared_supply_or_edge"].append(i)
        elif abs(h-g)>=2 and i+10<base["targets"]:
            pools["control_far_hours"].append(i)
    rng=np.random.default_rng(int(hashlib.sha256(d.scenario_id.encode()).hexdigest()[:8],16))
    samples={};best=q0
    for cat,v in pools.items():
        samples[cat]=[]
        for i in sorted(rng.choice(v,size=min(12,len(v)),replace=False).tolist()) if v else []:
            trial=order.copy()
            trial[i:i+2]=trial[i:i+2][::-1]
            q,stat=execute(fixed_move,c,plan,routes,ix,trial)
            assert np.array_equal(q[2][r.SL],q0[2][r.SL])
            m=p.metrics(c,q,0.)
            if q[0]<best[0]-1.e-5:best=q
            samples[cat].append(dict(pos=i,eur=q[0]-q0[0],
                co2=m["direct_co2_t"]-before["direct_co2_t"],targets=stat["targets"]-base["targets"]))
    return dict(id=d.scenario_id,base_targets=base["targets"],catalog={k:len(v) for k,v in pools.items()},
      swaps=samples,best_eur=best[0]-q0[0],best_co2=p.metrics(c,best,0.)["direct_co2_t"]-before["direct_co2_t"],
      audit=p.audit_physical(d,best))

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True)
    opt=a.parse_args();opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads((p.ROOT/"native_ramp_v1/cohort.json").read_bytes())["test"]
    rows=[]
    for i,row in enumerate(pool):
        dest=opt.out/(row["scenario_id"]+".json")
        if dest.exists():rec=json.loads(dest.read_bytes())
        else:
            rec=check(net,recipes,row)
            tmp=dest.with_suffix(".tmp"); tmp.write_text(json.dumps(rec));tmp.replace(dest)
        rows.append(rec);print(i+1,rec["id"],rec["best_eur"],flush=True)
    cats=list(rows[0]["swaps"])
    s=dict(n=len(rows),median_best_eur=float(np.median([x["best_eur"] for x in rows])),
      median_best_co2=float(np.median([x["best_co2"] for x in rows])),
      max_saving=-min(x["best_eur"] for x in rows),n_improv=sum(x["best_eur"]<-1.e-5 for x in rows),
      audit=max(x["audit"] for x in rows),groups={})
    for cat in cats:
        allswaps=[d for x in rows for d in x["swaps"][cat]]
        a=np.array([d["eur"] for d in allswaps])
        s["groups"][cat]=dict(n=len(a),win=int(np.sum(a<-1.e-5)),lose=int(np.sum(a>1.e-5)),
            min=float(a.min()) if len(a) else None,max=float(a.max()) if len(a) else None,
            budget_changes=sum(d["targets"]!=0 for d in allswaps))
    (opt.out/"summary.json").write_text(json.dumps(s,indent=2))
    print(json.dumps(s,indent=2),flush=True)

if __name__=="__main__":main()
