"""Evaluation only: attribute remaining exports relative to the latest hybrid."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from . import benchmark_native_market_nuclear_day as m
from .benchmark_native_decoder import as_plan
from .forensic_native_export_cut import compare
from research.three_papers.core import campaign,record
from src.operational_exit.physics import PHYSICS

def fossil_pairing(c,base,ref,dt):
    """Signed dispatch differences, on the same day and same native topology."""
    root=int(c.topology[-1,0])
    bp=np.asarray(base["p_thermal"])
    rp=np.asarray(ref["p_thermal"])
    db=rp-bp
    b_on=np.asarray(base["u_thermal"])>.5
    r_on=np.asarray(ref["u_thermal"])>.5
    nonroot=np.arange(bp.shape[0])!=root
    ex=(np.asarray(ref["net_export"])-np.asarray(ref["net_import"])
        -np.asarray(base["net_export"])+np.asarray(base["net_import"]))
    increase=db[root]>1.e-6
    sell=ex>1.e-6
    def energy(x): return float(dt*np.sum(x))
    root_pos=energy(db[root,increase])
    nonroot_reduced=energy(-db[nonroot].sum())
    return dict(
        root_added_mwh=root_pos,
        root_added_at_export_gain_mwh=energy(db[root,increase&sell]),
        root_added_when_hybrid_off_mwh=energy(db[root,increase&~b_on[root]]),
        root_added_when_both_on_mwh=energy(db[root,increase&b_on[root]&r_on[root]]),
        root_net_mwh=energy(db[root]),
        outside_net_reduction_mwh=nonroot_reduced,
        outside_reduction_same_hours_mwh=energy(-db[nonroot][:,increase].sum()),
        outside_gross_reduction_mwh=energy(np.maximum(-db[nonroot],0.)),
        outside_gross_reduction_ref_off_mwh=energy(np.maximum(-db[nonroot],0.)*(~r_on[nonroot])),
        whole_net_thermal_mwh=energy(db),
        root_added_offset_fraction=float(nonroot_reduced/root_pos) if root_pos>1.e-5 else 0.,
    )

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out","prior"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    ck=torch.load(opt.checkpoint,weights_only=True);torch.set_num_threads(1)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    root=campaign()
    rows=[]
    for it in json.loads(opt.cohort.read_bytes())["test"]:
        uid=it["scenario_id"];dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,p,*_=m.build(net,recipes,rank,ck,dict(file=it["path"],uuid=uid),[],m.CAP)
            p=m.finish(c,p);p,_=m.apply_bounded(c,p,[0.,100.,500.,2000.])
            p,_=m.diverse(c,p,"fill",m.prepare(c,14),8)
            current=m.a.verify(data,c,p)
            stored=json.loads((opt.prior/(uid+".json")).read_bytes())
            assert np.isclose(current["eur"],stored["di"]["eur"],rtol=1.e-10,atol=.001)
            catalog=json.loads((opt.prior.parent/"native_six_families_best_v2"/(uid+".json")).read_bytes())
            ref=record(root/"references"/it["family"]/(catalog["scenario_id"]+".json"))["result"]
            assert ref["physics"]==PHYSICS and ref["solver_limit"]==600 and ref["valid"]
            assert np.isclose(ref["validation"]["cost"],stored["ref"],rtol=1.e-10,atol=.001)
            v=ref["dispatch"]
            assert list(v["zones"])==list(data.zones) and list(v["lines"])==list(data.lines)
            g=compare(c,as_plan(p),v["values"],data.dt_hours)
            row=dict(family=it["family"],components={**g,**fossil_pairing(c,as_plan(p),v["values"],data.dt_hours)})
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(len(rows),row["components"]["pos_hours"],round(row["components"]["net_export_gain_mwh"]),flush=True)
    rep={}
    for k in {v["family"] for v in rows}:
        part=[v["components"] for v in rows if v["family"]==k]
        rep[k]=dict(n=len(part),median={b:median(i[b] for i in part) for b in part[0]})
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
