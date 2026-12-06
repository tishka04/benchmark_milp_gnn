"""Original shutdown menu, with a guarded continuation at 160 and 192 checks."""
import argparse
from collections import Counter
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as s
from .benchmark_native_cache_reinvest import prefixes, tail
from .benchmark_native_decoder import as_plan, SL
from .benchmark_native_signal_portfolio import guard
from .benchmark_native_topology_cache import PathCache, install
from .benchmark_low_transfer import evaluate


def run(net, recipes, rank, ck, rec, extended):
    with install(PathCache()):
        data, c, seed = s.plan(net, recipes, rank, ck, rec, "mixed")
        seed, *_ = s.apply(c, seed, "cover", 128)
        caps = (64, 96, 128, 160, 192) if extended else (64, 96, 128)
        states, checks = prefixes(c, seed, caps)
        initial = tail(c, states[64])
        best = old = initial
        seen = {id(states[64])}
        chosen = old_chosen = 64
        for cap in caps[1:]:
            q = states[cap]
            if id(q) not in seen:
                seen.add(id(q))
                p = tail(c, q)
                if guard(c, initial if cap <= 128 else old, p, True):
                    if p[0] < best[0] - 1e-7:
                        best, chosen = p, cap
            if cap == 128:
                old, old_chosen = best, chosen
        return data, c, best, chosen, checks, old, old_chosen


def validate(data, c, w, m, seconds):
    audit = evaluate(data, as_plan(w), model=m)
    assert not audit["infeasibilities"]
    assert np.isclose(audit["objective"], w[0], rtol=1e-10, atol=1e-4)
    return dict(d.metrics(c, w, seconds), audit=float(audit["max_violation"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for a in ("cohort", "checkpoint", "out"):
        parser.add_argument("--" + a, required=True, type=Path)
    opt = parser.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net, recipes = d.get_models()
    ck = torch.load(opt.checkpoint, weights_only=True)
    rank = d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows = []
    for i, rec in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst = opt.out / (rec["scenario_id"] + ".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        arms = ("control", "continuation")
        times = {a: [] for a in arms}
        plans = {}
        for rep in range(5):
            for a in (arms if (i + rep) % 2 == 0 else arms[::-1]):
                t = perf_counter()
                plans[a] = run(net, recipes, rank, ck, rec, a == "continuation")
                times[a].append(perf_counter() - t)
        data, c, old, base_cap, _, _, _ = plans["control"]
        _, _, new, cap, checks, replay, replay_cap = plans["continuation"]
        assert base_cap == replay_cap and old[:2] == replay[:2]
        assert all(np.array_equal(old[j], replay[j]) for j in (2, 3, 4, 5))
        assert not np.any(new[2][SL] > old[2][SL] + 1e-8)
        assert guard(c, old, new, True) and new[0] <= old[0] + 1e-7
        m = d.build_uc_model(data)
        row = dict(rec, baseline_cap=base_cap, cap=cap, actual_checks=checks)
        for a in arms:
            row[a] = validate(data, c, plans[a][2], m, float(np.median(times[a][1:])))
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(row))
        tmp.replace(dst)
        rows.append(row)
        print(i + 1, base_cap, cap, checks, round(new[0] - old[0]), flush=True)
    summary = dict(n=len(rows), chosen=Counter(r["cap"] for r in rows),
                   audit=max(r[a]["audit"] for r in rows for a in ("control", "continuation")))
    for name in ("eur", "eur_excl_ens", "ens", "direct_co2_t", "seconds", "gross_imports", "gross_exports"):
        delta = np.array([r["continuation"][name] - r["control"][name] for r in rows])
        summary[name] = dict(med=float(np.median(delta)), p90=float(np.quantile(delta, .9)),
                             lower=int(np.sum(delta < -1e-7)), higher=int(np.sum(delta > 1e-7)))
    (opt.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
