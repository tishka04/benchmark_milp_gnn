"""Evaluation only: update the archive's signed trade decomposition."""
from pathlib import Path
import json
from statistics import median

r=Path("research/decision_contracts/results")
cur=r/"native_routed_nuclear_archive_200_v1"
raw=r/"native_six_families_best_v2"
forensic=r/"native_six_families_best_cost_forensics_v2"
group={}
for p in cur.glob("*.json"):
    if p.stem=="summary":continue
    a=json.loads(p.read_bytes());b=json.loads((raw/p.name).read_bytes());d=json.loads((forensic/p.name).read_bytes())
    # Match the saved hybrid plan behind the attribution to the same archive run.
    assert abs((b["stack"]["eur"]-a["ref"])-d["eur"])<=.01
    tariff=.9*json.loads(Path(b["file"]).read_bytes())["econ_policy"]["price_cap"]
    md=lambda x: tariff*(x["gross_imports"]-x["gross_exports"])
    trade=sum(d["delta"][k] for k in ("exports","imports"))+md(a["di"])-md(b["stack"])
    gap=a["di"]["eur"]-a["ref"]
    target=max(0.,gap-.05*abs(a["ref"]))
    group.setdefault(a["family"],[]).append((trade,gap-trade,target,target/tariff,trade/gap if gap>1e-6 else 0.))
names=("trade_gap_eur","nontrade_gap_eur","target_gap_eur","zero_marginal_cost_trade_needed_mwh","trade_share_of_gap")
for k,vs in group.items():
    print(k,len(vs),{n:median(v[i] for v in vs) for i,n in enumerate(names)})
