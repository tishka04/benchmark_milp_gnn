"""Check whether the archived HiGHS exports use more terminal reservoir water."""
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


def compare(c,base,ref,dt):
    root=int(c.topology[-1,0])
    def delta(k):
        return np.asarray(ref[k])-np.asarray(base[k])
    h=delta("h_release")*dt;sp=delta("h_spill")*dt
    end=-delta("h_level")[:,-1]
    assert np.max(np.abs(h.sum(1)+sp.sum(1)-end))<1e-3
    thermal=delta("p_thermal")*dt
    on=delta("u_thermal")
    increased=(on[root]>.5)
    extra=np.maximum(thermal[root],0.)
    return dict(anchor_hydro_release_mwh=float(h[root].sum()),anchor_lower_terminal_mwh=float(end[root]),
        anchor_avoided_spill_mwh=float(-sp[root].sum()),system_hydro_release_mwh=float(h.sum()),
        system_lower_terminal_mwh=float(end.sum()),system_avoided_spill_mwh=float(-sp.sum()),
        anchor_fossil_mwh=float(thermal[root].sum()),rest_fossil_mwh=float(thermal.sum()-thermal[root].sum()),
        anchor_added_on_h=int(increased.sum()),anchor_fossil_on_added_hours_mwh=float(extra[increased].sum()),
        anchor_fossil_on_common_hours_mwh=float(extra[~increased].sum()))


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