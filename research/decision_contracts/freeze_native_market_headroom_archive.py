from pathlib import Path
import json
from hashlib import sha256
r=Path("research/decision_contracts/results")
a=r/"native_six_families_best_v2"
b=r/"native_routed_nuclear_archive_200_v1"
o=r/"native_market_headroom_archive_24_v1"
o.mkdir(exist_ok=True,parents=True)
z=[]
for f in ("high_criticality_scenarios","persona_mathematician_scenarios"):
    group=[]
    for p in b.glob("*.json"):
        if p.stem=="summary":continue
        row=json.loads(p.read_bytes())
        if row["family"]!=f:continue
        s=json.loads((a/p.name).read_bytes())
        group.append((sha256(("market-headroom-v1:"+p.stem).encode()).hexdigest(),
                      dict(path=s["file"],scenario_id=p.stem,family=f,ref=row["ref"])))
    assert len(group)==100
    z.extend(row for _,row in sorted(group)[:12])
(o/"cohort.json").write_text(json.dumps(dict(test=z),indent=2))
