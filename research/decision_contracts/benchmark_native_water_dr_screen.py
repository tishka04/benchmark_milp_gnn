"""Compare sequential water reclears on the same strong final plan."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_coverage_echo as e
from .benchmark_native_early_water_reserve import H, HQ
from .benchmark_native_dr_cancel import undo
from .benchmark_native_dr_cancel_screened import undo_screened
from .benchmark_native_hydro_retime import move

m = e.m

def reroute(c, q, order, routes):
    x, f, blocks = q[2], q[4], q[3]
    cost = water = 0.
    count = 0
    for target in order:
        if target.startswith("cancel"):
            fn = undo_screened if target == "cancel_screened" else undo
            x, f, blocks, g, k, v = fn(x, f, blocks, c.st, c.costs, c.dr_cost, *routes, True)
        else:
            x, f, g, v, k = move(x, f, c.st, c.costs, *routes, True)
            water += v
        cost += g
        count += k
    assert np.array_equal(x[HQ, :, -1], q[2][HQ, :, -1])
    return (q[0] - cost, q[1], x, blocks, f, q[5]), count, water

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "cohort", "out"):
        parser.add_argument("--" + k, required=True, type=Path)
    opt = parser.parse_args()
    opt.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    ck = torch.load(opt.checkpoint, weights_only=True)
    rank = m.a.d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    net, recipes = m.a.d.get_models()
    cases = json.loads(opt.cohort.read_bytes())["test"]
    conf = opt.out / "protocol.json"
    frozen = json.dumps(dict(ids=[r["scenario_id"] for r in cases],
                             code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if conf.exists():
        assert conf.read_text() == frozen
    else:
        conf.write_text(frozen)
    orders = dict(reference=("cancel","thermal"), screened=("cancel_screened","thermal"))
    names = tuple(orders)
    rows = []
    for i, it in enumerate(cases):
        dst = opt.out / (it["scenario_id"] + ".json")
        if dst.exists():
            row = json.loads(dst.read_bytes())
        else:
            t0 = perf_counter()
            data, c, _, q, _, _ = e.replay(net, recipes, rank, ck, dict(file=it["path"], uuid=it["scenario_id"]), [])
            base = m.a.verify(data, c, q)
            row = dict(base=dict(base, seconds=perf_counter() - t0))
            times = {a: [] for a in names}
            plans = {}; arrays = {}
            for rep in range(4):
                k = (rep+i) % len(names)
                for a in names[k:] + names[:k]:
                    t0 = perf_counter()
                    z, nr, v = reroute(c, q, orders[a], m.prepare(c, 14))
                    metrics = m.a.verify(data, c, z)
                    guard = (metrics["eur"] < base["eur"] - 1e-6
                             and metrics["direct_co2_t"] <= base["direct_co2_t"] + 1e-6
                             and np.all(z[2][m.SL] <= q[2][m.SL] + 1e-7))
                    times[a].append(perf_counter() - t0)
                    arrays[a] = z[2:]
                    plans[a] = dict(metrics if guard else base, raw_delta=metrics["eur"] - base["eur"],
                                    accepted=int(guard), moves=nr, thermal_water_mwh=v)
            assert all(np.array_equal(a,b) for a,b in zip(arrays["reference"], arrays["screened"]))
            for key in ("eur","ens","direct_co2_t","moves","thermal_water_mwh"):
                assert abs(plans["reference"][key]-plans["screened"][key]) < 1e-8, key
            for a in names:
                row[a] = dict(plans[a], add_seconds=median(times[a][1:]))
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1, [(a, round(row[a]["eur"]-row["base"]["eur"]), row[a]["accepted"]) for a in names], flush=True)
    ans = dict(n=len(rows))
    for a in names:
        ans[a] = {}
        for k in ("eur", "ens", "direct_co2_t", "add_seconds", "moves", "thermal_water_mwh"):
            x = np.asarray([r[a][k] - (r["base"][k] if k in r["base"] and k != "moves" else 0.)
                            for r in rows])
            ans[a][k] = dict(med=float(np.median(x)), p90=float(np.quantile(x, .9)), total=float(x.sum()),
                             lower=int((x < -1e-6).sum()), higher=int((x > 1e-6).sum()))
    (opt.out / "summary.json").write_text(json.dumps(ans, indent=2))
    print(ans, flush=True)

if __name__ == "__main__":
    main()
