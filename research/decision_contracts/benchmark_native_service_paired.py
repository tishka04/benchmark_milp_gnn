"""Per-scenario joined readout for the offline native service comparison."""
import argparse,csv,json
from pathlib import Path
from statistics import median
from src.milp.scenario_loader import load_scenario_data

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("eval",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    network=json.loads(a.eval.read_bytes())["test"]
    joined=[]
    for r in network:
        p=a.out/(r["group"]+"_"+r["scenario_id"]+".json")
        if not p.exists(): continue
        mi=json.loads(p.read_bytes())
        if "eur" not in mi: continue
        d=load_scenario_data(Path(r["path"]))
        assert d.scenario_id==mi["scenario_id"]==r["scenario_id"]
        # The native objective penalizes hourly MW unserved, not MWh before dt conversion.
        voll_eur_mwh=d.voll/d.dt_hours
        n=r["net_point"]; h=r["rule_point"]
        diff=n["eur"]-mi["eur"]; delta=n["ue"]-mi["ue"]
        joined.append(dict(group=r["group"],scenario_id=r["scenario_id"],path=r["path"],zones=r["zones"],
            net_eur=n["eur"],milp_eur=mi["eur"],rule_eur=h["eur"],
            net_ue_mwh=n["ue"],milp_ue_mwh=mi["ue"],rule_ue_mwh=h["ue"],
            net_minus_incumbent_eur=diff,net_minus_incumbent_excluding_voll_eur=diff-delta*voll_eur_mwh,
            net_gap_pct=100*diff/abs(mi["eur"]) if abs(mi["eur"])>1.e-6 else None,
            net_minus_milp_mwh=delta,milp_termination=mi["termination"],
            regret_eur_lower=max(0.,diff),regret_eur_upper=n["eur"]-mi["lower_bound"] if mi["lower_bound"] is not None else None,
            milp_lower_bound=mi["lower_bound"],milp_internal_gap_pct=mi.get("reported_gap_pct")))
    if joined:
        with (a.out/"paired_comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=joined[0].keys());w.writeheader();w.writerows(joined)
    for g in ("low","medium","high","all"):
        rr=[r for r in joined if r["group"]==g or g=="all"]
        if not rr: continue
        med=lambda k: median([r[k] for r in rr if r[k] is not None])
        print(g,len(rr),"median diff, ex-voll, pct, EUE, regret bracket",
                *(med(k) for k in ("net_minus_incumbent_eur","net_minus_incumbent_excluding_voll_eur",
                 "net_gap_pct","net_minus_milp_mwh","regret_eur_lower","regret_eur_upper")),
                "cheaper and no worse service",sum(r["net_minus_incumbent_eur"]<-.01 and r["net_minus_milp_mwh"]<=1.e-6 for r in rr),
                flush=True)

if __name__=="__main__":
    main()

