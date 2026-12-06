"""Report final frozen coordinate sweep performance vs independent MILP@30s."""
import argparse,json
from pathlib import Path
from statistics import median

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path);a=p.parse_args()
    base=json.loads((a.out/"evaluation.json").read_bytes())
    rows=base["rows"]; paired=[]
    for r in rows:
        f=a.out/"refs30"/(r["scenario_id"]+".json")
        if not f.exists():continue
        y=json.loads(f.read_bytes())
        assert y["scenario_id"]==r["scenario_id"]
        if "eur" not in y:continue
        x=dict(scenario_id=r["scenario_id"],path=r["path"],milp_eur=y["eur"],milp_ue=y["ue"],
               lower_bound=y["lower_bound"],termination=y["termination"])
        for arm in ("ranker","trim","local","fixed","neural"):
            cost,ue=(r[arm+"_eur"],r[arm+"_ue"]) if arm in ("ranker","trim") else (r[arm]["eur"],r[arm]["ue"])
            lb=y["lower_bound"]
            if lb is not None:assert cost>=lb-1.e-3
            x[arm]=dict(eur=cost,ue=ue,delta=cost-y["eur"],
              floor=max(0.,cost-y["eur"]),ceiling=cost-lb if lb is not None else None,
              gap_pct=100*(cost-y["eur"])/abs(y["eur"]) if abs(y["eur"])>1.e-7 else None)
        paired.append(x)
    med=lambda a:median(a) if a else None
    s=dict(n=len(paired),expected=len(rows),optimal=sum(r["termination"]=="optimal" for r in paired),
           milp_ue_median=med([r["milp_ue"] for r in paired]),
           arms={arm:dict(**{key:med([r[arm][key] for r in paired if r[arm][key] is not None])
            for key in ("delta","floor","ceiling","gap_pct","ue")},within_5=sum(
            r[arm]["gap_pct"] is not None and r[arm]["gap_pct"]<=5. for r in paired))
            for arm in ("ranker","trim","local","fixed","neural")})
    (a.out/"paired.json").write_text(json.dumps(dict(summary=s,rows=paired),indent=2),encoding="utf-8")
    print(json.dumps(s,indent=2),flush=True)

if __name__=="__main__":main()

