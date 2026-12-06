"""Pair-matched programmed ReLU caps for distilled and nonlearned charging."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_clean_charge_distill as cd
from .benchmark_native_weight_programmed import lower, fixed_min, fixed_max


def nominations(inp, student, weights):
    x,m,p=cd.features(*inp)
    with torch.inference_mode():
        score=student((torch.from_numpy(x[m])-weights["avg"])/weights["scale"]).flatten().numpy()
    allowed=[]
    for v in (score,p[m]):
        ids=np.flatnonzero(m)
        mask=np.zeros(m.shape,dtype=bool)
        mask.flat[ids[np.argsort(-v,kind="stable")[:64]]]=True
        allowed.append(mask)
    return allowed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cohort","checkpoint","student","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    env=dict(vars(cd),fixed_min=fixed_min,fixed_max=fixed_max)
    lower(cd.room_path,"fixed_room",env)
    program=lower(cd.execute,"fixed_charging_caps",env)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=cd.b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=cd.b.d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    weights=torch.load(opt.student,weights_only=True)
    student=cd.model()
    student.load_state_dict(weights["weights"])
    student.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,q=cd.plan(net,recipes,rank,ck,r,"control")
            audit=cd.b.d.build_uc_model(data)
            rr,ix=cd.PathCache()(c,8)
            inp=(q[2],q[4],c.st,c.costs,rr,ix)
            masks=nominations(inp,student,weights)
            row=dict(r)
            for name,mask in zip(("student","physics"),masks):
                inputs=(*inp,mask,False)
                ref=cd.execute(*inputs)
                prog=program(*inputs)
                for k in (0,1,2,4,5):
                    np.testing.assert_allclose(ref[k],prog[k],rtol=0.,atol=1.e-6 if k==2 else 1.e-8)
                assert ref[3]==prog[3]
                before=cd.validate(q,ref,data,c,audit,0.)
                after=cd.validate(q,prog,data,c,audit,0.)
                lat=[[],[]]
                funcs=(cd.execute,program)
                for j in range(32):
                    for k in ((0,1) if j%2==0 else (1,0)):
                        t=perf_counter()
                        funcs[k](*inputs)
                        lat[k].append(perf_counter()-t)
                row[name]=dict(ref=before,prog=after,
                               max_array=float(max(np.abs(ref[k]-prog[k]).max(initial=0.) for k in (0,1))),
                               cost_error=float(abs(ref[2]-prog[2])),
                               ref_ms=1000*median(lat[0]),prog_ms=1000*median(lat[1]))
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1,[(a,row[a]["max_array"],round(row[a]["prog_ms"]-row[a]["ref_ms"],3))
                    for a in ("student","physics")],flush=True)
    summary={}
    for a in ("student","physics"):
        v=[r[a] for r in rows]
        dt=[r["prog_ms"]-r["ref_ms"] for r in v]
        summary[a]=dict(n=len(v),max_error=max(r["max_array"] for r in v),
                        max_cost_error=max(r["cost_error"] for r in v),
                        stage_delta_ms=median(dt),faster=sum(z<0. for z in dt),
                        max_audit=max(r[k]["audit"] for r in v for k in ("ref","prog")))
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
