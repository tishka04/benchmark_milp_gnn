"""Offline stress test of two cheap water-reservation triggers (no solver)."""
import argparse
import json
from pathlib import Path
from statistics import median

def compare(folder):
    ids = json.loads((folder / "protocol.json").read_bytes())["ids"]
    rows = [json.loads((folder / (s + ".json")).read_bytes()) for s in ids]
    assert len(rows) == 24 and len(set(ids)) == 24
    gross = [r["base"]["eur"] - r["persist"]["eur"] for r in rows]
    co2 = [r["base"]["direct_co2_t"] - r["persist"]["direct_co2_t"] for r in rows]
    dur = [r["persist"]["seconds"] - r["base"]["seconds"] for r in rows]
    ans = {}
    for key, pred in {
        "any": lambda x: x["moved"] > 1e-7,
        "volume_250": lambda x: x["moved"] >= 250,
        "four_reservoirs": lambda x: x["reservoirs"] >= 4,
    }.items():
        select = [pred(r["persist"]) for r in rows]
        ans[key] = dict(replays=sum(select), wins=sum(g > 1e-6 and f for g, f in zip(gross, select)),
            retained_eur=sum(g for g, f in zip(gross, select) if f),
            retained_t=sum(g for g, f in zip(co2, select) if f),
            idealized_extra_seconds_median=median(t if f else 0 for t, f in zip(dur, select)))
    ans["always"] = dict(replays=len(rows), wins=sum(g > 1e-6 for g in gross), retained_eur=sum(gross),
        retained_t=sum(co2), idealized_extra_seconds_median=median(dur))
    return ans

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    o = parser.parse_args()
    result = dict(note="Paired replay cost assumed zero for skips; excludes prescreen cost. Retrospective only.",
                  dev=compare(o.dev), validation=compare(o.validation))
    o.out.parent.mkdir(parents=True, exist_ok=True)
    o.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
