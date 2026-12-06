"""Offline thermal-gap attribution with the frozen hybrid and archived long HiGHS incumbents."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from .forensic_native_best_archive import campaign, record, d, execute, PHYSICS
from .benchmark_native_decoder import T,U,TM,SL,as_plan
from .benchmark_native_thermal_floor import floor

FAMILIES=("high_criticality_scenarios","persona_mathematician_scenarios")


def attribution(c,q,other,dt):
    calc = lambda x: float(np.sum(x)*dt)
    decoded=q[2]
    ref=np.asarray(other["p_thermal"])
    ens=np.asarray(other["unserved"])
    limits=floor(c,decoded)
    min_output=c.st[:,TM,None]*decoded[U]
    p=decoded[T]
    assert p.shape==ref.shape and p.shape==ens.shape and (p>=limits-1.e-7).all()
    cut=limits-ref
    excess=p-ref
    gap=calc(excess)
    # These constraints omit nodal balances. These are lower bounds on how
    # much the incumbent profile cannot be reconstructed at fixed commitments,
    # not causal attributions of a fuel cost gap.
    return dict(hybrid_ens=calc(decoded[SL]),reference_ens=calc(ens),
                signed_fossil_gap=gap,
                signed_minimum_minus_ref=calc(min_output-ref),
                signed_floor_minus_ref=calc(cut),
                global_fuel_lower_bound=max(0.,calc(cut)),
                hourly_profile_shortfall=calc(np.maximum(cut.sum(axis=0),0.)),
                zonal_hourly_profile_shortfall=calc(np.maximum(cut,0.)),
                positive_cell_gap=calc(np.maximum(excess,0.)),
                negative_cell_gap=calc(np.maximum(-excess,0.)),
                min_locked_positive_gap=calc(np.maximum(min_output-ref,0.)),
                ramp_locked_positive_increment=calc(np.maximum(cut,0.)-np.maximum(min_output-ref,0.)),
                dispatch_above_floor_positive_gap=calc(np.maximum(excess,0.)-np.maximum(cut,0.)),
                cells_hybrid_on_ref_off=int(np.count_nonzero((decoded[U]>.5)&(ref<1.e-6))),
                mwh_hybrid_on_ref_zero=calc(np.where((decoded[U]>.5)&(ref<1.e-6),p,0.)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("eval","checkpoint","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--per-family",type=int,default=12)
    a=parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(a.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    all_cases=[json.loads((a.eval/(k+".json")).read_bytes())
               for k in json.loads((a.eval/"protocol.json").read_bytes())["ids"]]
    sel=[]
    for f in FAMILIES:
        family=[r for r in all_cases if r["family"]==f]
        sel+=sorted(family,key=lambda r:sha256(("thermal-floor-v2:"+r["uuid"]).encode()).hexdigest())[:a.per_family]
    (a.out/"protocol.json").write_text(json.dumps(dict(ids=[r["uuid"] for r in sel],per_family=a.per_family)))
    root=campaign()
    rows=[]
    for i,r in enumerate(sel):
        dst=a.out/(r["uuid"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,q=execute(net,recipes,rank,ck,r)
            assert np.isclose(q[0],r["stack"]["cost"],rtol=1e-10,atol=1.e-3)
            ref=record(root/"references"/r["family"]/(r["scenario_id"]+".json"))["result"]
            assert ref["physics"]==PHYSICS and ref["solver_limit"]==600 and ref["valid"]
            assert np.isclose(ref["validation"]["cost"],r["reference_cost"],rtol=1e-10,atol=1.e-3)
            v=ref["dispatch"]
            assert list(v["zones"])==list(data.zones) and list(v["lines"])==list(data.lines)
            row=dict(family=r["family"],uuid=r["uuid"],proven=r["reference_certified"],
                     parts=attribution(c,q,v["values"],data.dt_hours))
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        p=row["parts"]
        print(i+1,r["family"],*(round(p[k]) for k in ("signed_fossil_gap","global_fuel_lower_bound","zonal_hourly_profile_shortfall")),flush=True)
    report={}
    for f in FAMILIES:
        rr=[r for r in rows if r["family"]==f]
        matched=[r for r in rr if max(r["parts"]["hybrid_ens"],r["parts"]["reference_ens"])<.001]
        def stats(g):
            ratios=[r["parts"]["global_fuel_lower_bound"]/r["parts"]["signed_fossil_gap"]
                    for r in g if r["parts"]["signed_fossil_gap"]>1.e-5]
            return dict(n=len(g),proven=sum(r["proven"] for r in g),
                        medians={k:median(r["parts"][k] for r in g) for k in g[0]["parts"]} if g else {},
                        paired_locked_fraction_median=median(ratios) if ratios else None,
                        positive_gap_n=len(ratios), floor_above_ref=sum(r["parts"]["global_fuel_lower_bound"]>1.e-5 for r in g))
        report[f]=dict(all=stats(rr),negligible_ens=stats(matched))
    (a.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
