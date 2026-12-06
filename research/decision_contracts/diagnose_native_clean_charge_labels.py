"""Solver-free initial-state singleton replay for on-trajectory zero labels."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median

import numpy as np
import torch

from . import benchmark_native_clean_charge_distill as cd
from .diagnose_native_clean_charge_shortlist import select


def pick(ids, scores, n, width, used, rng=None):
    if rng is None:
        order = np.argsort(-scores[ids], kind="stable")
    else:
        order = rng.permutation(len(ids))
    out, keys = [], set()
    for i in ids[order]:
        i = int(i)
        if i in used or i//width in keys:
            continue
        keys.add(i//width)
        used.add(i)
        out.append(i)
        if len(out)==n:
            break
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cohort","checkpoint","student","out"):
        parser.add_argument("--"+key, type=Path, required=True)
    opt = parser.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net, recipes = cd.b.d.get_models()
    ck = torch.load(opt.checkpoint, weights_only=True)
    rank = cd.b.d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    weights = torch.load(opt.student, weights_only=True)
    student = cd.model()
    student.load_state_dict(weights["weights"])
    student.eval()
    rows = []
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst = opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row = json.loads(dst.read_bytes())
        else:
            data,c,q = cd.plan(net,recipes,rank,ck,r,"control")
            audit = cd.b.d.build_uc_model(data)
            rr,ix = cd.PathCache()(c,8)
            inp = (q[2],q[4],c.st,c.costs,rr,ix)
            features,eligible,physical = cd.features(*inp)
            idx = np.flatnonzero(eligible)
            with torch.inference_mode():
                scores = student((torch.from_numpy(features[eligible])-weights["avg"])/weights["scale"]).flatten().numpy()
            lscores = np.zeros(eligible.size)
            lscores[idx] = scores
            phys64 = select(idx,physical[eligible],eligible.shape,True)
            stud64 = select(idx,scores,eligible.shape,True)
            trace = cd.execute(*inp,np.ones(eligible.shape,dtype=bool),True)
            reference = cd.raw(*inp)
            assert all(np.array_equal(a,b) for a,b in zip(trace[:-1],reference))
            nz = trace[-1] > 0.
            p = eligible & ~nz & (physical>0.)
            used=set()
            target={
                "teacher_positive": pick(np.flatnonzero(nz),trace[-1].ravel(),6,eligible.shape[-1],used),
                "physics_top_zero": pick(np.flatnonzero(p & phys64),physical.ravel(),8,eligible.shape[-1],used),
                "student_top_zero": pick(np.flatnonzero(eligible & ~nz & stud64),lscores,8,eligible.shape[-1],used),
                "random_zero_positive_score": pick(np.flatnonzero(p),physical.ravel(),8,eligible.shape[-1],used,np.random.default_rng(5500+i)),
                "random_zero_zero_score": pick(np.flatnonzero(eligible & ~nz & (physical==0.)),physical.ravel(),8,eligible.shape[-1],used,np.random.default_rng(6500+i)),
            }
            row = dict(r, positive_teacher=int(nz.sum()), samples={})
            mask=np.zeros(eligible.shape,dtype=bool)
            top_val,top_gain=None,0.
            for k, ids in target.items():
                samples = []
                for ix1 in ids:
                    mask.flat[ix1]=True
                    replay=cd.execute(*inp,mask,False)
                    mask.flat[ix1]=False
                    g=float(replay[2])
                    if g > top_gain:
                        top_gain,top_val=g,replay
                    samples.append(dict(index=int(ix1),trace_eur=float(trace[-1].flat[ix1]),
                                        initial_eur=g, physical_eur=float(physical.flat[ix1])))
                row["samples"][k]=samples
            if top_val is not None:
                row["audit_peak_gain"]=cd.validate(q,top_val,data,c,audit,0.)["audit"]
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,len(v),sum(x["initial_eur"]>1e-6 for x in v))
                   for k,v in row["samples"].items()],flush=True)
    report=dict(n=len(rows),max_audit=max(r.get("audit_peak_gain",0.) for r in rows),samples={})
    for k in rows[0]["samples"]:
        vals=[x for r in rows for x in r["samples"][k]]
        pos=[x["initial_eur"] for x in vals if x["initial_eur"]>1e-6]
        report["samples"][k]=dict(n=len(vals), positive=len(pos),
                                   median_positive_eur=median(pos) if pos else None,
                                   positive_eur=sum(pos))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
