"""Match the newest audited hybrid against saved reference cost and thermal components."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_decoder import as_plan
from .benchmark_native_stacked_final_gate import prefixes,finish
from .benchmark_native_decoder import SL
from .forensic_native_fuel_envelope import attribution
from .forensic_native_export_cut import compare
from research.three_papers.core import campaign,record
from src.operational_exit.physics import PHYSICS,validate_dispatch


def main():
    parser=ArgumentParser(description=__doc__)
    for a in ("eval","checkpoint","check","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    files=[opt.eval/(k+".json") for k in json.loads((opt.eval/"protocol.json").read_bytes())["ids"]]
    allcases=[json.loads(f.read_bytes()) for f in files]
    cases=[r for r in allcases if r["family"] in ("high_criticality_scenarios","persona_mathematician_scenarios")]
    root=campaign()
    rows=[]
    for i,r in enumerate(cases):
        dst=opt.out/(r["uuid"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,memo,old,new=prefixes(net,recipes,rank,ck,r,"stacked")
        q=finish(c,old,memo)
        if new is not old:
            candidate=finish(c,new,memo)
            om,nm=d.metrics(c,q,0.),d.metrics(c,candidate,0.)
            if (nm["eur"]<=om["eur"]+1.e-6 and nm["direct_co2_t"]<=om["direct_co2_t"]+1.e-6 and
                np.all(candidate[2][SL]<=q[2][SL]+1.e-8)):
                q=candidate
        disp=dict(physics=PHYSICS,zones=data.zones,periods=data.periods,lines=list(data.lines),
                  values={k:v.tolist() for k,v in as_plan(q).items()})
        audit=validate_dispatch(data,disp)
        assert audit["valid"] and np.isclose(audit["cost"],q[0],rtol=1e-10,atol=1e-3)
        expected=json.loads((opt.check/(r["uuid"]+".json")).read_bytes())
        assert np.isclose(audit["cost"],expected["old"]["eur"],rtol=1e-10,atol=1.e-3) or np.isclose(audit["cost"],expected["refreshed8"]["eur"],rtol=1e-10,atol=1.e-3)
        ref=record(root/"references"/r["family"]/(r["scenario_id"]+".json"))["result"]
        assert ref["physics"]==PHYSICS and ref["solver_limit"]==600 and ref["valid"]
        parts=attribution(c,q,ref["dispatch"]["values"],data.dt_hours)
        export=compare(c,disp["values"],ref["dispatch"]["values"],data.dt_hours)
        mx=np.asarray(ref["dispatch"]["values"]["net_export"])
        my=np.asarray(disp["values"]["net_export"])
        export["signed_extra_exports"]=float(data.dt_hours*np.sum(mx-my))
        ref=ref["validation"]
        assert np.isclose(ref["cost"],r["reference_cost"],rtol=1e-10,atol=1e-3)
        mc,hc=audit["cost_components"],ref["cost_components"]
        assert set(mc)==set(hc)
        delta={k:mc[k]-hc[k] for k in mc}
        assert np.isclose(sum(delta.values()),audit["cost"]-ref["cost"],rtol=1e-9,atol=1e-3)
        row=dict(family=r["family"],proven=r["reference_certified"],uuid=r["uuid"],delta=delta,thermal=parts,export=export,reprice_100=sum(delta.values())-delta["exports"]+100.*export["signed_extra_exports"],
                 eur=audit["cost"]-ref["cost"],ens=audit["ens_mwh"]-ref["ens_mwh"], hybrid_ens=audit["ens_mwh"], reference_ens=ref["ens_mwh"])
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,r["family"],round(row["eur"]),flush=True)
    report={}
    for f in sorted({r["family"] for r in rows}):
        rr=[r for r in rows if r["family"]==f]
        matched=[r for r in rr if r["hybrid_ens"]<.001 and r["reference_ens"]<.001]
        pos=[r["thermal"] for r in matched if r["thermal"]["signed_fossil_gap"]>1.e-5]
        frac=[x["global_fuel_lower_bound"]/x["signed_fossil_gap"] for x in pos]
        report[f]=dict(same_negligible_ens_n=len(matched), thermal_locked_fraction_med=median(frac) if frac else None, thermal_locked_gap_count=sum(x["global_fuel_lower_bound"]>1.e-5 for x in pos),thermal_positive_gap=len(pos),
                       reprice_100_med=median(r["reprice_100"] for r in matched),
                       median_export_mechanism={k:median(r["export"][k] for r in matched) for k in matched[0]["export"]},
                       same_negligible_ens_cost_gap=median(r["eur"] for r in matched) if matched else None,
                       same_negligible_ens_component_gaps={k:median(r["delta"][k] for r in matched) for k in matched[0]["delta"]} if matched else {},
                       n=len(rr),proven=sum(r["proven"] for r in rr),
                       total_paired_median_eur=median(r["eur"] for r in rr),
                       ens_paired_median_mwh=median(r["ens"] for r in rr),
                       components={k:median(r["delta"][k] for r in rr) for k in rr[0]["delta"]})
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
