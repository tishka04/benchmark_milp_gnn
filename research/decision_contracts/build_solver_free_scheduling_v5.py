"""Build the standalone LaTeX note from the paired experiment JSONs."""
import json
from pathlib import Path
import numpy as np
from .coupled_reserve_report import pair


def main():
    root=Path(__file__).parent
    q=[json.loads((root/"results"/f"coverage_{s}.json").read_text(encoding="utf-8"))
       for s in (9970313,11293127)]
    case_names={"known_normal":"Ordinary, known grid","known_front":"Front, known grid",
                "known_new":"New weather, known grid","near_new":"New weather, moderate stress",
                "far_new":"New weather, severe stress"}
    report={}
    rows=[]
    for case,label in case_names.items():
        first=True
        for arm,arm_name in (("control","Nominal training"),("coverage","Expanded training")):
            vals=np.stack([z["test"][case]["comp"][arm]["2.0"]["service"]["delta"] for z in q])
            def form(a):
                aa,bb=sorted(a)
                return f"${aa:+.2f}$ to ${bb:+.2f}$"
            rows.append(" & ".join([label if first else "",arm_name,form(vals[:,0]/1000),
                                    form(vals[:,1]),form(vals[:,2])])+r" \\")
            first=False
        rows.append(r"\addlinespace")
        report[case]={str(z["seed"]):dict(
            contrasts={n:p for n,p in
               {"coverage_vs_control":pair(z["test"][case],"coverage","control",z["seed"])}.items()},
            deadline={n:p["2.0"]["service"] for n,p in z["test"][case]["comp"].items()},
            coverage={n:p["2.0"]["completion"] for n,p in z["test"][case]["comp"].items()},
            decomp=z["test"][case]["decomp"],timing=z["test"][case]["times"]) for z in q}
    (root/"results"/"coverage_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    table=r"""\begin{table}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Policy minus compiled service-aware heuristic at two milliseconds. Each cell gives the range of the two cohort means, not a confidence interval. Positive values are worse for the policy.}
\label{tab:coverage}
\begin{tabular}{@{}llrrr@{}}
\toprule
Test condition & Policy & Cost (kEUR/day) & Reserve (MWh) & Emergency (MWh)\\
\midrule
"""+'\n'.join(rows[:-1])+r"""
\bottomrule
\end{tabular}
\end{table}"""
    t=(root/"solver_free_scheduling_v5_template.tex").read_text(encoding="utf-8-sig")
    t=t.replace("@@TABLE@@",table)
    t=t.replace("@@ABSTRACT@@",
        "Coverage training cuts the reserve gap on moderately stressed test grids, but neither moderate nor severe stress shows a replicated joint advantage on cost and both service outcomes.")
    t=t.replace("@@RESULTS@@",r"""
On ordinary days, the expanded-training policy reduced cost by EUR 8.56--9.57k, emergency energy by 21.19--21.70 MWh, and reserve shortfall by 0.36--0.43 MWh; all two-sided 95\% paired bootstrap intervals favored it in both cohorts. Deadline completion was 99.64--100\% for the expanded policy across cells and 99.88--100\% for the heuristic; per-cell neural p95 was 0.091--0.167 ms. The cohort-day paired statistics cover all 120 distinct test days in each cell.

Under moderate stress and new weather, expanding training coverage reduced the reserve gap against the rule from 11.25 to 0.26 MWh in one cohort and from 5.97 to 3.29 MWh in the other. The augmented policy was EUR 0.51--1.40k cheaper and used 14.81--23.29 MWh less emergency energy than the rule. The reserve difference nevertheless had a 95\% interval of $[-0.85,1.33]$ MWh in the first cohort and $[1.77,4.91]$ MWh in the second. In the severe stress cell, the policy cost EUR 3.44--3.91k more and missed 2.08--15.65 MWh more reserve. Its emergency-energy difference changed sign across cohorts.

At moderate stress the augmented policy's fixed-energy reserve floor was 8.52 and 10.61 MWh, better than the rule's realized reserve shortfall of 13.31 and 12.81 MWh, respectively. It left 5.05 and 5.50 MWh of avoidable deficit in its reserve commands. Under severe stress, by contrast, the corresponding floor alone was 84.45 and 97.42 MWh, already above the rule's 83.21 and 85.10 MWh. Reallocating reserve at the same energy plan can thus explain the moderate-stress loss, but cannot eliminate the whole reserve loss under severe stress.
""")
    t=t.replace("@@DISCUSSION@@",
        "A direct neural policy can win against a compiled comparator on the ordinary portion of this benchmark, without calling a solver at training or inference. The stronger claim that it wins under physical and meteorological shift is unsupported. In moderate stress, improving the training distribution materially helps and reserve allocation becomes the limiting decision. In severe stress, the energy schedule itself must protect more deliverable reserve. In both cases an aggregate economic score would conceal an operational trade-off. This is a scoped negative result about the tested policies and stress scenarios, not an impossibility result.")
    assert "@@" not in t
    (root/"solver_free_scheduling_v5.tex").write_text(t,encoding="utf-8")


if __name__=="__main__":
    main()

