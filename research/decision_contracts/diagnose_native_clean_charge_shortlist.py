"""Diagnose clean-charge shortlist coverage, and test diversity on development only."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_clean_charge_distill as cd


def select(ids, scores, shape, diversify=False, limit=64):
    ranked = ids[np.argsort(-scores, kind="stable")]
    if diversify:
        nz, nk, nt, _ = shape
        found = []
        deferred = []
        old_keys, new_keys = set(), set()
        for i in ranked:
            device, old, new = int(i) // (nt*nt), (int(i)//nt) % nt, int(i) % nt
            ko, kn = (device,old), (device,new)
            if ko not in old_keys and kn not in new_keys:
                found.append(i)
                old_keys.add(ko)
                new_keys.add(kn)
                if len(found)==limit:
                    break
            else:
                deferred.append(i)
        ranked = np.asarray((found + deferred)[:limit], dtype=np.int64)
    keep = np.zeros(shape, dtype=bool)
    keep.flat[ranked[:limit]] = True
    return keep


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
    arms = ("physics","student","physics_diverse","student_diverse")
    rows = []
    for i, r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst = opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row = json.loads(dst.read_bytes())
        else:
            data,c,q = cd.plan(net,recipes,rank,ck,r,"control")
            audit = cd.b.d.build_uc_model(data)
            rr,ix = cd.PathCache()(c,8)
            inp = (q[2],q[4],c.st,c.costs,rr,ix)
            features,eligible,physical = cd.features(*inp)
            ids = np.flatnonzero(eligible)
            trace = cd.execute(*inp,np.ones(eligible.shape,dtype=bool),True)
            reference = cd.raw(*inp)
            assert all(np.array_equal(a,b) for a,b in zip(trace[:-1],reference))
            positive = trace[-1] > 0.
            replay = cd.execute(*inp,positive,False)
            assert all(np.array_equal(a,b) for a,b in zip(replay[:-1],reference))
            expected = trace[-1].sum()
            row = dict(r, teacher_eur=float(expected), teacher_pairs=int(positive.sum()),
                       teacher_positive_outside_initial_mask=int(np.count_nonzero(positive & ~eligible)))
            teacher_times = []
            setup_times = []
            for _ in range(5):
                t0 = perf_counter()
                r1,i1 = cd.PathCache()(c,8)
                cd.raw(q[2],q[4],c.st,c.costs,r1,i1)
                teacher_times.append(perf_counter()-t0)
                t0 = perf_counter()
                r1,i1 = cd.PathCache()(c,8)
                cd.features(q[2],q[4],c.st,c.costs,r1,i1)
                setup_times.append(perf_counter()-t0)
            row["teacher_full_stage_seconds"] = median(teacher_times)
            row["ranking_common_setup_seconds"] = median(setup_times)
            row["base"] = cd.b.validate(data,c,q,audit,0.)
            row["teacher"] = cd.validate(q,trace,data,c,audit,0.)
            for arm in arms:
                def run():
                    start = perf_counter()
                    if arm.startswith("student"):
                        with torch.inference_mode():
                            v = student((torch.from_numpy(features[eligible])-weights["avg"])/weights["scale"]).flatten().numpy()
                    else:
                        v = physical[eligible]
                    keep = select(ids,v,eligible.shape,arm.endswith("_diverse"))
                    result = cd.execute(*inp,keep,False)
                    return keep,result,perf_counter()-start
                keep,val,_ = run()
                elapsed = median(run()[2] for _ in range(5))
                selected = np.argwhere(keep)
                row[arm] = dict(cd.validate(q,val,data,c,audit,elapsed),
                                selected=int(keep.sum()),
                                matched=int(np.count_nonzero(keep & positive)),
                                covered_eur=float(trace[-1][keep].sum()),
                                unique_old=len(set(map(tuple,selected[:,[0,1,2]]))),
                                unique_new=len(set(map(tuple,selected[:,[0,1,3]]))))
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1, row["teacher_pairs"], [
            (a,row[a]["matched"],round(row[a]["covered_eur"]),round(row[a]["eur"]-row["teacher"]["eur"]))
            for a in arms], flush=True)
    s = dict(n=len(rows), teacher_pairs=sum(r["teacher_pairs"] for r in rows),
             teacher_eur=sum(r["teacher_eur"] for r in rows),
             teacher_positive_outside_initial_mask=sum(r["teacher_positive_outside_initial_mask"] for r in rows))
    for arm in arms:
        ref = arm.replace("_diverse","")
        deltas = {}
        for k in ("eur","ens","direct_co2_t","seconds"):
            z = np.array([r[arm][k]-r[ref][k] for r in rows])
            deltas[k] = dict(median=float(np.median(z)),p90=float(np.quantile(z,.9)),
                             lower=int(np.sum(z< -1e-6)),higher=int(np.sum(z>1e-6)))
        s[arm] = dict(covered_pairs=sum(r[arm]["matched"] for r in rows),
                      covered_eur=sum(r[arm]["covered_eur"] for r in rows),
                      total_realized_eur=sum(r["base"]["eur"]-r[arm]["eur"] for r in rows),
                      median_unique_old=median(r[arm]["unique_old"] for r in rows),
                      median_unique_new=median(r[arm]["unique_new"] for r in rows),
                      max_audit=max(r[arm]["audit"] for r in rows), delta_vs_top64=deltas)
        if all("teacher_full_stage_seconds" in r for r in rows):
            z = np.array([r[arm]["seconds"] + r["ranking_common_setup_seconds"] - r["teacher_full_stage_seconds"] for r in rows])
            s[arm]["stage_seconds_vs_full_teacher"] = dict(median=float(np.median(z)),p90=float(np.quantile(z,.9)),faster=int(np.sum(z<0.)))
    (opt.out/"summary.json").write_text(json.dumps(s,indent=2))
    print(json.dumps(s,indent=2),flush=True)


if __name__ == "__main__":
    main()
