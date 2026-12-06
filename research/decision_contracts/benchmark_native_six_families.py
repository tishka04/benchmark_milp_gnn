"""Frozen fixed-weight tree policy against the corrected operational-exit archive."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, sys
from pathlib import Path
from statistics import median
from time import perf_counter
from collections import Counter
import numpy as np
from research.three_papers.core import campaign,FAMILIES,METHODS,read,verify,record,digest,sha
from .benchmark_native_spill_tree import static,tree,graph_layer,get_models,torch,SL,T
from .benchmark_native_decoder import as_plan
from src.milp.defaults import THERMAL
from src.operational_exit.physics import PHYSICS,validate_dispatch

NEW="fixed_graph"
NAMES=dict(highs="HiGHS",rh="RH-MO+LP",pipeline="Pipeline",jepa="JEPA",fixed_graph="Poids fixes")
GROUPS=("Low","Medium","High","Battery–VRE","Network operator","Mathematician")
RATE=THERMAL.emission_rate_t_per_mwh

def solve_new(case,net,recipes):
    t=perf_counter();d,c,b,rr,ix=static(net,recipes,dict(case,path=case["file"],scenario_id=case["uuid"]))
    q,f=b[2].copy(),b[4].copy()
    margin=c.costs[6]-c.costs[4]
    x=graph_layer(q,f,*tree(c.topology),True) if margin>0. else 0.
    plan=(b[0]-max(0.,margin)*x,b[1],q,b[3],f,b[5])
    values={k:v.tolist() for k,v in as_plan(plan).items()}
    disp=dict(physics=PHYSICS,zones=d.zones,periods=d.periods,lines=list(d.lines),values=values)
    check=validate_dispatch(d,disp)
    if not check["valid"]: raise ValueError(f"{case['key']} {check}")
    if not math.isclose(check["cost"],plan[0],rel_tol=1.e-9,abs_tol=1.e-3):
        raise ValueError((case["key"],check["cost"],plan[0]))
    return dict(success=True,cost=check["cost"],ens=check["ens_mwh"],co2=float(q[T].sum()*d.dt_hours*RATE),
                seconds=perf_counter()-t,status="valid_return")

def historical(rec,dt,budget,case):
    sec=rec.get("exit_s");x=rec.get("result") or {}
    ok=bool(rec["success"] and rec["complete"] and rec["all_processes_exited"] and
            not rec["forced"] and rec["returncode"]==0 and sec is not None and sec<=budget)
    base=dict(success=ok,seconds=sec,status=rec["status"])
    if not ok: return base
    disp=x["dispatch"];v=x["validation"]
    assert v["valid"] and disp["physics"]==PHYSICS
    base.update(cost=v["cost"],ens=v["ens_mwh"],
                co2=float(np.sum(disp["values"]["p_thermal"])*dt*RATE))
    return base

def report(rows,out,budget,complete):
    metrics=("cost_gap_pct","seconds","ens","co2")
    methods=(*METHODS,NEW)
    summary=[];pair=[]
    for fam,lab in zip(FAMILIES,GROUPS):
        a=[r for r in rows if r["family"]==fam]
        if not a: continue
        joint=[r for r in a if all(r[m]["success"] for m in methods)]
        for m in methods:
            valid=[r for r in a if r[m]["success"]]
            results=dict(family=fam,label=lab,method=m,n=len(a),returned=len(valid),all_methods_common=len(joint))
            for k in metrics:
                z=[r[m][k] for r in valid if r[m].get(k) is not None]
                results[k]=float(np.median(z)) if z else None
                results[k+"_p90"]=float(np.quantile(z,.90)) if z else None
            summary.append(results)
        for m in METHODS:
            z=[r for r in a if r[m]["success"] and r[NEW]["success"]]
            res=dict(family=fam,label=lab,against=m,n_total=len(a),n_pair=len(z))
            for k in (*metrics,"cost"):
                x=[r[NEW][k]-r[m][k] for r in z if r[NEW].get(k) is not None and r[m].get(k) is not None]
                res[k]=float(np.median(x)) if x else None
                res[k+"_wins"]=sum(i< -1.e-7 for i in x)
            pair.append(res)
    for name,value in (("summary",summary),("paired",pair)):
        if value:
            with (out/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(value[0]));w.writeheader();w.writerows(value)
    (out/"summary.json").write_text(json.dumps(dict(n=len(rows),complete=complete,budget=budget,summary=summary,paired=pair),indent=2),encoding="utf-8")
    if complete: plot(summary,out,budget)

def plot(summary,out,budget):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods=(*METHODS,NEW)
    cols=("#2878a0","#767280","#b87623","#1b857b","#b63c57")
    spec=[("cost_gap_pct","Écart de coût à la référence (%)","symlog",1),
          ("seconds","Temps de calcul (s)","log",1),
          ("ens","Énergie non servie (MWh)","symlog",1),
          ("co2","Émissions directes (kt CO₂)","symlog",.1)]
    fig,axes=plt.subplots(2,2,figsize=(14,9.3),sharex=True)
    by={(r["label"],r["method"]):r for r in summary}
    x=np.arange(len(GROUPS))
    for ax,(key,title,scale,threshold) in zip(axes.flat,spec):
        for i,(m,color) in enumerate(zip(methods,cols)):
            for j,g in enumerate(GROUPS):
                r=by.get((g,m),{});v=r.get(key)
                if v is None:continue
                dx=(i-2)*.155
                if key=="co2":v/=1000.
                ax.scatter(j+dx,v,s=54,color=color,marker="D" if m==NEW else "o",
                           edgecolor="white",linewidth=.4,zorder=4)
                if key=="seconds" and r["returned"]<r["n"]:
                    ax.annotate(f"{r['returned']}/{r['n']}",(j+dx,v),xytext=(0,7),
                                textcoords="offset points",ha="center",fontsize=6,rotation=35)
        if scale=="symlog": ax.set_yscale(scale,linthresh=threshold)
        else: ax.set_yscale(scale)
        if key=="cost_gap_pct":ax.axhline(0,color="#69737b",linewidth=1)
        ax.set_title(title,loc="left",fontweight="bold",fontsize=12)
        ax.grid(axis="y",alpha=.22);ax.spines[["top","right"]].set_visible(False)
        ax.set_xticks(x,GROUPS,rotation=13,ha="right");ax.set_xlim(-.48,len(GROUPS)-.52)
    handles=[plt.Line2D([0],[0],marker="D" if m==NEW else "o",linestyle="None",color=c,label=NAMES[m])
             for m,c in zip(methods,cols)]
    fig.legend(handles=handles,loc="upper center",ncol=5,frameon=False,bbox_to_anchor=(.5,.895))
    fig.suptitle("Flexibilité électrique : comparaison sur six familles",x=.06,y=.988,ha="left",fontsize=21,fontweight="bold")
    fig.text(.06,.929,f"Budget historique : {budget:g} s. Référence longue : HiGHS (jusqu’à 600 s).",fontsize=11)
    fig.text(.06,.035,"Médianes des plans valides rendus dans le budget. Sans fraction : 100/100. Sinon la fraction donne le taux de retour ; "
            "les méthodes n’ont pas toujours réussi sur les mêmes cas.\n"
            "Temps : chargement du scénario → plan validé pour le bloc gelé, processus préchargé ; "
            "temps de sortie mesurés par la campagne pour les autres.",fontsize=9)
    fig.subplots_adjust(left=.085,right=.97,bottom=.15,top=.835,hspace=.22,wspace=.27)
    fig.savefig(out/"comparaison_six_familles.png",dpi=180,bbox_inches="tight")
    fig.savefig(out/"comparaison_six_familles.pdf",bbox_inches="tight")
    plt.close(fig)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path,required=True);a.add_argument("--budget",type=int,default=120)
    a.add_argument("--limit",type=int,default=100);a.add_argument("--report-only",action="store_true")
    opt=a.parse_args();out=opt.out;out.mkdir(parents=True,exist_ok=True)
    p=campaign();manifest=verify(read(p/"manifest.json"))
    assert manifest["physics"]==PHYSICS
    cases={f:sorted((c for c in manifest["cohort"] if c["family"]==f),
                    key=lambda c:hashlib.sha256(("fixed-tree-v1|"+c["uuid"]).encode()).hexdigest())[:opt.limit] for f in FAMILIES}
    queue=[cases[f][i] for i in range(max(map(len,cases.values()))) for f in FAMILIES if i<len(cases[f])]
    rows=[]
    if not opt.report_only:
        wanted={c["key"] for c in queue}
        from src.operational_exit.budget_reserve import evaluation_schedule
        cal=record(p/"calibration.json");amend=record(p/"budget_reserve_amendment.json")
        mh=digest(manifest);lookup={}
        for item in evaluation_schedule(manifest,cal,amend,extra=False):
            if item["key"] in wanted and item["budget"]==opt.budget and item["repetition"]==0:
                identity=dict(item,manifest_hash=mh)
                lookup[item["key"],item["method"]]=identity,p/"experiments"/(digest(identity)+".json")
        assert len(lookup)==len(queue)*len(METHODS)
        torch.set_num_threads(1); net,recipes=get_models()
    for c in queue:
        file=out/(c["uuid"]+".json")
        if file.exists():
            row=read(file)
            assert row["key"]==c["key"] and row["budget"]==opt.budget
            rows.append(row);continue
        if opt.report_only: continue
        assert sha(c["file"])==c["scenario_sha256"] and c["dt_hours"]==1
        ref=record(p/"references"/c["family"]/(c["scenario_id"]+".json"))["result"]
        assert ref["physics"]==PHYSICS and ref["solver_limit"]==600
        vr=ref["validation"] if ref["valid"] else {}
        row=dict(c,budget=opt.budget,reference_cost=vr.get("cost"),
                 reference_certified=bool(ref["proven_optimal"]),reference_bound=ref.get("bound"))
        try:
            row[NEW]=solve_new(c,net,recipes)
            if row[NEW]["seconds"]>opt.budget:row[NEW].update(success=False,status="over_budget")
        except (ValueError,AssertionError) as err:
            row[NEW]=dict(success=False,status="invalid_or_unsupported",error=repr(err))
        for m in METHODS:
            identity,path=lookup[c["key"],m]
            row[m]=historical(record(path,identity),c["dt_hours"],opt.budget,c)
        for m in (*METHODS,NEW):
            v=row[m];u=row["reference_cost"]
            v["cost_gap_pct"]=100.*(v["cost"]-u)/abs(u) if v.get("success") and u is not None and abs(u)>1. else None
        temp=file.with_suffix(".tmp");temp.write_text(json.dumps(row,ensure_ascii=False),encoding="utf-8");temp.replace(file)
        rows.append(row);print(len(rows),c["key"],row[NEW]["status"],row[NEW].get("seconds"),flush=True)
        if len(rows)%6==0: report(rows,out,opt.budget,False)
    report(rows,out,opt.budget,len(rows)==len(queue))
    print("finished",len(rows),"/",len(queue),Counter(r[NEW]["status"] for r in rows),flush=True)

if __name__=="__main__": main()

