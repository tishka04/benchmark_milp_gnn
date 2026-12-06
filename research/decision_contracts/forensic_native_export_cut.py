"""Locate additional HiGHS exports relative to saturated cuts of a frozen plan."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_decoder import as_plan
from .benchmark_native_stack_archive import execute
from research.three_papers.core import campaign,record
from src.operational_exit.physics import PHYSICS

TERMS=dict(fossil=(("p_thermal",1),),nuclear=(("p_nuclear",1),),
           vre=(("p_solar",1),("p_wind",1)),hydro=(("h_release",1),),
           storage=(("b_discharge",1),("pumped_discharge",1),("b_charge",-1),("pumped_charge",-1)),
           demand_response=(("dr_shed",1),("dr_recover",-1)),ens=(("unserved",1),),
           less_disposal=(("overgen_spill",-1),))


def compare(c,base,ref,dt):
    # Partition by the FIRST edge with no upward headroom, from the market.
    nz,H=np.asarray(base["p_thermal"]).shape
    d={k:np.asarray(ref[k])-np.asarray(base[k]) for k in ["flow","net_export","net_import",
        *(n for terms in TERMS.values() for n,_ in terms)]}
    root=int(c.topology[-1,0])
    inside=np.zeros((nz,H),bool)
    inside[root]=True
    border=np.zeros(H)
    for z,p,l,sg,cap in c.topology[-2::-1]:
        z,p,l=int(z),int(p),int(l)
        inside[z]=inside[p] & (cap-sg*np.asarray(base["flow"])[l]>1e-6)
        border+=np.where(inside[p]&~inside[z],sg*d["flow"][l],0.)
    hchange=d["net_export"]-d["net_import"]
    comp={g:sum(v*d[k] for k,v in pairs) for g,pairs in TERMS.items()}
    lhs=sum((a*inside).sum(0) for a in comp.values())+border
    assert np.max(np.abs(lhs-hchange))<1e-3
    assert np.max(border)<1e-3
    pos=hchange>1e-6
    return dict(pos_hours=int(pos.sum()),net_export_gain_mwh=float(dt*hchange[pos].sum()),
        boundary_delta_mwh=float(dt*border[pos].sum()),median_connected_zones=float(np.median(inside.sum(0))),
        export_increase_while_no_import_mwh=float(dt*d["net_export"][pos & (np.asarray(base["net_import"])<1e-6)].sum()),
        **{g:float(dt*(a*inside)[:,pos].sum()) for g,a in comp.items()})


def main():
    parser=ArgumentParser(description=__doc__)
    for a in ("eval","checkpoint","out"):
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
            row=json.loads(dst.read_bytes())
        else:
            data,c,q=execute(net,recipes,rank,ck,r)
            assert np.isclose(q[0],r["stack"]["cost"],rtol=1e-10,atol=1e-3)
            ref=record(root/"references"/r["family"]/(r["scenario_id"]+".json"))["result"]
            assert ref["physics"]==PHYSICS and ref["solver_limit"]==600 and ref["valid"]
            assert np.isclose(ref["validation"]["cost"],r["reference_cost"],rtol=1e-10,atol=1e-3)
            v=ref["dispatch"]
            assert list(v["zones"])==list(data.zones) and list(v["lines"])==list(data.lines)
            g=compare(c,as_plan(q),v["values"],data.dt_hours)
            row=dict(family=r["family"],proven=r["reference_certified"],uuid=r["uuid"],components=g)
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,r["family"],row["components"],flush=True)
    report={}
    for f in sorted({r["family"] for r in rows}):
        rr=[r for r in rows if r["family"]==f]
        report[f]=dict(n=len(rr),proven=sum(r["proven"] for r in rr),
                       medians={k:median(r["components"][k] for r in rr) for k in rr[0]["components"]})
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()