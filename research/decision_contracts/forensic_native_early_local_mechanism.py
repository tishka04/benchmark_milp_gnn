"""Attribute the gains of scoped early commitments to physical cost components."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from . import benchmark_native_clean_first_local as d
from .benchmark_native_decoder import as_plan,H,C,B,O,WW,SW
from src.operational_exit.physics import PHYSICS,validate_dispatch
m=d.m

def audit(data,p):
    disp=dict(physics=PHYSICS,zones=data.zones,periods=data.periods,lines=list(data.lines),
              values={k:v.tolist() for k,v in as_plan(p).items()})
    a=validate_dispatch(data,disp)
    assert a["valid"] and np.isclose(p[0],a["cost"],rtol=1.e-10,atol=.001)
    return a

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","cohort","previous","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    m.clean_offers=d.e.d.offers_sparse
    d.cfd.propose=d.local_propose
    cohort=json.loads(opt.cohort.read_bytes())["test"]
    paired=[]
    for it in cohort:
        prev=json.loads((opt.previous/(it["scenario_id"]+".json")).read_bytes())
        paired.append((it,prev,bool(prev["ranked"]["accepted"])))
    gains=[r for r in paired if r[2]]
    controls=sorted((r for r in paired if not r[2]),
                    key=lambda r:hashlib.sha256(r[0]["scenario_id"].encode()).hexdigest())[:len(gains)]
    rows=[]
    for it,prev,keep in gains+controls:
        uid=it["scenario_id"];dest=opt.out/(uid+".json")
        if dest.exists():
            row=json.loads(dest.read_bytes())
        else:
            r=dict(file=it["path"],uuid=uid)
            data,c,p,q,acts,meta=d.e.replay(net,recipes,rank,ck,r,[])
            with d.cfd.install("ranked"):
                b,cc,p2,z,_,_=d.e.replay(net,recipes,rank,ck,r,[])
            assert tuple(data.zones)==tuple(b.zones)
            aa=audit(data,q);bb=audit(b,z)
            assert np.isclose(aa["cost"],prev["base"]["eur"],rtol=1.e-10,atol=.001)
            assert np.isclose(bb["cost"]-aa["cost"],prev["ranked"]["raw_delta"],rtol=1.e-8,atol=.01)
            dd={k:float(bb["cost_components"][k]-aa["cost_components"][k]) for k in aa["cost_components"]}
            assert np.isclose(sum(dd.values()),bb["cost"]-aa["cost"],rtol=1.e-8,atol=.01)
            x=q[2];y=z[2];dt=c.costs[0]
            vals={k:float((y[a]-x[a]).sum()*dt) for k,a in
                  (("hydro",H),("charging",C),("discharging",B),("thermal",m.T),
                   ("nuclear",m.N),("disp",O),("windspill",WW),("solarspill",SW))}
            vals["starts"]=int(round((y[m.V]-x[m.V]).sum()))
            vals["absolute_hydro_profile_change"]=float(.5*dt*np.abs(y[H]-x[H]).sum())
            vals["absolute_battery_profile_change"]=float(.5*dt*(np.abs(y[C]-x[C]).sum()+np.abs(y[B]-x[B]).sum()))
            row=dict(kept=keep,components=dd,volumes=vals,delta=bb["cost"]-aa["cost"],
                     increased_zonal_ens=float(np.maximum(0.,y[m.SL]-x[m.SL]).sum()*dt))
            tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dest)
        rows.append(row)
        print(len(rows),row["kept"],round(row["delta"]),flush=True)
    ans={}
    for kept in (True,False):
        subset=[r for r in rows if r["kept"]==kept]
        if subset:
            ans[str(kept)]=dict(n=len(subset),aggregate={group:{k:sum(r[group][k] for r in subset)
                              for k in subset[0][group]} for group in ("components","volumes")})
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()