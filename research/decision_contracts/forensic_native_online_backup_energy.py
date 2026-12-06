"""Reconcile two fixed-service thermal-backup plans using native energy balance."""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from .benchmark_native_shutdown_online_backup import run,d,cover,bridge
from .benchmark_native_decoder import T,U,V,N,SO,WI,H,C,B,P,PD,O,DS,DX,SL,Q,PQ,DB


def balance(c,old,new):
    a,b=old[2],new[2]
    dt=c.costs[0]
    add=b-a
    calc=lambda x: float(dt*np.sum(x))
    retired=(a[U]>.5)&(b[U]<=.5)
    thermal_down=np.maximum(-add[T],0.)
    thermal_up=np.maximum(add[T],0.)
    row=dict(fossil_removed_shutdown=calc(thermal_down[retired]),
             fossil_removed_other=calc(thermal_down[~retired]),fossil_added=calc(thermal_up),
             fossil_net_saved=-calc(add[T]),
             nuclear_added=calc(add[N]),reservoir_hydro_added=calc(add[H]),
             wind_added=calc(add[WI]),solar_added=calc(add[SO]),
             change_net_imports=calc(new[5][0]-old[5][0]-new[5][1]+old[5][1]),
             battery_net_charge_reduced=-calc(add[C]-add[B]),
             pumped_net_charge_reduced=-calc(add[P]-add[PD]),
             overgen_reduced=-calc(add[O]),dr_net_delivery=calc(add[DS]-add[DX]),
             change_in_ens=calc(add[SL]),startups_removed=float(-add[V].sum()))
    assert np.array_equal(a[SL],b[SL])
    assert np.array_equal(a[[Q,PQ,DB],:,-1],b[[Q,PQ,DB],:,-1])
    rhs=sum(row[k] for k in ("nuclear_added","reservoir_hydro_added","wind_added","solar_added",
                              "change_net_imports","battery_net_charge_reduced","pumped_net_charge_reduced",
                              "overgen_reduced","dr_net_delivery","change_in_ens"))
    row["balance_error"]=row["fossil_net_saved"]-rhs
    assert abs(row["balance_error"])<1.e-6,row
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","records","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        sid=r["scenario_id"]
        dst=opt.out/(sid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            saved=json.loads((opt.records/(sid+".json")).read_bytes())
            row=dict(r,eur=saved["reallocation"]["eur"]-saved["control"]["eur"],
                       co2=saved["reallocation"]["direct_co2_t"]-saved["control"]["direct_co2_t"])
            if saved["reallocation"]["reallocations"]==0 and abs(row["eur"])<1.e-7 and abs(row["co2"])<1.e-7:
                row["unchanged"]=True
            else:
                _,c,q=cover.plan(net,recipes,rank,ck,r,"mixed")
                q,*_=cover.apply(c,q,"cover",128)
                q,_=bridge(c,q,4,64)
                q,_=bridge(c,q,8,64)
                old,_=run(c,q,False,16)
                new,_=run(c,q,True,16)
                for k,plan in (("control",old),("reallocation",new)):
                    a=d.metrics(c,plan,0.)
                    for field in ("eur","ens","direct_co2_t","gross_imports","gross_exports"):
                        assert np.isclose(a[field],saved[k][field],rtol=0.,atol=1.e-5),(k,field,a[field],saved[k][field])
                row["decomposition"]=balance(c,old,new)
                row["unchanged"]=False
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1,r["zones"],row["unchanged"],round(row["eur"]),flush=True)
    changed=[r for r in rows if not r["unchanged"]]
    report=dict(n=len(rows),with_reconstruction=len(changed),checks={})
    for name,pool in (("changed",changed),("cost_carbon_wins",[r for r in changed if r["co2"]< -1.e-6 and r["eur"]< -1.e-6])):
        if pool:
            report["checks"][name]=dict(n=len(pool))
            report["checks"][name]["aggregate"]={k:float(sum(r["decomposition"][k] for r in pool)) for k in pool[0]["decomposition"]}
            report["checks"][name]["max_abs_balance_error"]=max(abs(r["decomposition"]["balance_error"]) for r in pool)
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
