"""Compare the final hydro rule to archived HiGHS references, evaluation only."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_water_local_reclear as w

m = w.m

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "prior", "checkpoint", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    opt = parser.parse_args()
    opt.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    net, recipes = m.a.d.get_models()
    ck = torch.load(opt.checkpoint, weights_only=True)
    rank = m.a.d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    m.clean_offers = w.e.d.offers_sparse
    ids = sorted(p.stem for p in opt.prior.glob("*.json") if p.stem != "summary")
    assert len(ids) == 200 and len(set(ids)) == 200
    protocol = opt.out / "protocol.json"
    frozen = json.dumps(dict(ids=ids, code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if protocol.exists():
        assert protocol.read_text() == frozen
    else:
        protocol.write_text(frozen)
    rows = []
    for uid in ids:
        dst = opt.out / (uid + ".json")
        if dst.exists():
            row = json.loads(dst.read_bytes())
        else:
            r = json.loads((opt.archive / (uid + ".json")).read_bytes())
            assert r["uuid"] == uid
            data, c, _, q, _, _ = w.e.replay(net, recipes, rank, ck, dict(file=r["file"], uuid=uid), [])
            base = m.a.verify(data, c, q)
            ts = []
            for _ in range(4):
                t0 = perf_counter()
                z, nr, v = w.reroute(c, q, ("thermal",), m.prepare(c, 14))
                result = m.a.verify(data, c, z)
                ts.append(perf_counter() - t0)
            assert np.array_equal(z[2][m.SL], q[2][m.SL])
            assert result["eur"] <= base["eur"] + 1e-5 and result["direct_co2_t"] <= base["direct_co2_t"] + 1e-6
            # References have no effect on plan generation or selection.
            previous = json.loads((opt.prior / (uid + ".json")).read_bytes())
            for key in ("eur", "direct_co2_t", "ens"):
                assert np.isclose(base[key], previous["cover"][key], atol=0.001, rtol=1e-10), (uid, key)
            assert r["family"] == previous["family"] and r["reference_cost"] == previous["ref"]
            row = dict(family=previous["family"], ref=previous["ref"], bound=previous["bound"],
                       proven=previous["proven"], base=base, hydro=result, add_seconds=median(ts[1:]),
                       moves=nr, water_mwh=v)
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        if len(rows) % 10 == 0:
            print(len(rows), row["family"], flush=True)
    ans = {}
    for family in sorted({r["family"] for r in rows}):
        rr = [r for r in rows if r["family"] == family]
        res = ans[family] = dict(n=len(rr), proven=sum(r["proven"] for r in rr))
        assert len(rr) == 100
        for arm in ("base", "hydro"):
            gaps = [(r[arm]["eur"]-r["ref"])*100/abs(r["ref"]) for r in rr]
            bounded = [(r[arm]["eur"]-r["bound"])*100/abs(r["bound"]) for r in rr
                       if r["bound"] is not None and np.isfinite(r["bound"]) and abs(r["bound"])>1]
            res[arm] = dict(median=float(np.median(gaps)), p90=float(np.quantile(gaps,.9)),
                            within5=sum(g<=5 for g in gaps), bounded=len(bounded),
                            bounded_within5=sum(g<=5 for g in bounded))
        for key in ("eur","ens","direct_co2_t","add_seconds","water_mwh"):
            delta = np.asarray([r["hydro"][key]-r["base"][key] if key in r["base"] else r[key] for r in rr])
            res[key] = dict(median=float(np.median(delta)), total=float(delta.sum()),
                            wins=int((delta< -1e-6).sum()), losses=int((delta>1e-6).sum()),
                            p90=float(np.quantile(delta,.9)))
    (opt.out / "summary.json").write_text(json.dumps(ans,indent=2))
    print(ans, flush=True)

if __name__ == "__main__":
    main()
