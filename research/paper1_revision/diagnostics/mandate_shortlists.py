"""Re-score archived plans. Run with python -m research.paper1_revision.diagnostics.mandate_shortlists."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.paper1_weights.data import HOME as WEIGHTS_HOME, target
from .development_shortlists import FAMILIES, RUN, development_data


MANUSCRIPTS = Path(__file__).resolve().parents[2] / "three_papers/manuscripts"
FIXED = MANUSCRIPTS.parents[1] / "paper1_fixed_days/runs/pilot_v1/analysis"
PROFILES = {"Service": "service4_co2", "Cost": "cost_priority", "Time": "time_priority",
            "Emissions": "co2_priority", "Balanced": "equal4"}
TERMS = ["ens_term", "cost_term", "time_term", "co2_term"]
WEIGHTS = (40, 60, 80)
CASE_PREFIX = {**FAMILIES, "low_criticality_scenarios": "L",
               "medium_criticality_scenarios": "M", "persona_vre_battery_scenarios": "R"}


def top_cases(scores, quota):
    ranked = scores.nlargest(quota + 1)
    if len(ranked) <= quota or ranked.iloc[quota - 1] <= ranked.iloc[quota]:
        raise ValueError(f"No unique top {quota} cases for {scores.name}.")
    return set(ranked.index[:quota])


def weighted_scores(terms, weight):
    main = weight / 100
    other = (1 - main) / 3
    scores = pd.DataFrame(index=terms.index)
    for label, term in zip(("Service", "Cost", "Time", "Emissions"), TERMS):
        scores[label] = main * terms[term] + other * terms.drop(columns=term).sum(axis=1)
    scores["Balanced"] = terms.mean(axis=1)
    return scores


def plot(variants, switches):
    colors = ["#437486", "#295269", "#163d52", "#916535"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85), gridspec_kw={"width_ratios": [1.12, 1]})
    fig.subplots_adjust(left=.18, right=.95, top=.80, bottom=.22, wspace=.89)
    panels = [
        (axes[0], ["40%", "60%", "80%", "Service rule"],
         [len(set.intersection(*choices.values())) for choices in variants.values()],
         "Cases on all five lists", [0, 20, 40, 60], colors),
        (axes[1], list(switches), list(switches.values()),
         "Places replaced at 80%", [0, 2, 4], "#437486"),
    ]
    for ax, labels, values, title, ticks, color in panels:
        rows = np.arange(len(labels))
        ax.barh(rows, values, height=.54, color=color)
        ax.set_yticks(rows, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, ticks[-1] * 1.12)
        ax.set_xticks(ticks)
        ax.set_title(title, fontsize=11, weight="semibold", loc="left", pad=12)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dde4e7", linewidth=.65)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=4)
        for i, value in enumerate(values):
            ax.text(value + ticks[-1] * .023, i, str(value), va="center", fontsize=9.5)
    fig.savefig(MANUSCRIPTS / "figures/vt_mandate_sensitivity.pdf",
                metadata={"Title": "Sensitivity of review lists to the planning mandate",
                          "CreationDate": None, "ModDate": None})
    plt.close(fig)


def case_labels(cases):
    return ", ".join(sorted(CASE_PREFIX[case.split("/")[0]] + "-" + case.rsplit("_", 1)[1]
                            for case in cases)) or "---"


def write_table(baseline, new, strict):
    rows = [
        r"\begin{table}[htbp]\centering\small",
        r"\begin{tabularx}{\linewidth}{@{}lXX@{}}\toprule",
        r"Review priority & Leaving the list & Entering the list\\\midrule",
    ]
    for key in PROFILES:
        rows.append(f"{key} & {case_labels(baseline[key] - new[key])} & "
                    + case_labels(new[key] - baseline[key]) + r"\\")
    rows += [r"\midrule",
             f"Service rule & {case_labels(baseline['Service'] - strict)} & "
             + case_labels(strict - baseline["Service"]) + r"\\",
             r"\bottomrule\end{tabularx}",
             r"\caption{Changes to the two-minute review lists. The first five rows compare "
             r"80\% with the 60\% baseline at 60 places per list. The last row compares the "
             r"baseline service list with the 60 largest shares of demand unserved among plans "
             r"breaching the service limit. Prefixes denote scenario families: L, M and H for "
             r"low, medium and high initial difficulty; R for renewables and storage, N for grid "
             r"structure, and D for discrete scheduling decisions.}",
             r"\label{tab:mandate_switches}\end{table}"]
    path = MANUSCRIPTS / "paper1/results/vt_mandate_switches.tex"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def check_screening():
    audit = RUN / "shortlists_120s"
    hits = pd.read_csv(audit / "pooled.csv").query(
        "quota == 10 and cohort == 'independent' and target == 'cost_priority'"
    ).set_index("method")
    methods = ["tailored", "balanced", "dimensions"]
    print("cost cases recovered", hits.loc[methods, "hits"].to_dict())
    missed = pd.read_csv(audit / "missed_cases.csv").query(
        "quota == 10 and cohort == 'independent' and target == 'cost_priority' and method in @methods"
    )
    assert not missed.duplicated(["group", "method"]).any()
    common = missed.groupby("group").filter(lambda rows: len(rows) == len(methods))
    worst = common.loc[common.gap_eur.idxmax()]
    obs = pd.read_parquet(RUN / "physical_campaign/external_observations.parquet")
    plan = obs.query("budget == 120").set_index("group").loc[worst.group]
    np.testing.assert_allclose(worst.gap_eur, plan.cost - plan.reference_cost)
    print("largest shared missed cost overrun", worst.group, worst.gap_eur,
          "fraction of absolute reference", worst.gap_eur / abs(plan.reference_cost))


def main():
    cfg = json.loads((WEIGHTS_HOME / "protocol.json").read_text())
    _, updated = development_data()
    day = updated.xs(120, level="budget").assign(budget=120)
    assert len(day) == 600 and day.feasible.all() and day.index.is_unique
    terms = pd.DataFrame([target(row, cfg, cfg["policies"]["equal4"])
                          for row in day.to_dict("records")], index=day.index)[TERMS]
    original_scores = day[list(PROFILES.values())].set_axis(list(PROFILES), axis=1)
    np.testing.assert_allclose(weighted_scores(terms, 60), original_scores, atol=1e-12)
    variants = {w: {p: top_cases(s, 60) for p, s in weighted_scores(terms, w).items()}
                for w in WEIGHTS}
    baseline = variants[60]
    breaches = day.ens_mwh > cfg["zero_ens_tolerance_mwh"]
    strict = top_cases((day.ens_mwh / day.demand_mwh)[breaches], 60)
    variants["strict"] = {**baseline, "Service": strict}
    switches = {p: len(baseline[p] - variants[80][p]) for p in PROFILES}
    for name, lists in variants.items():
        core = set.intersection(*lists.values())
        common60 = set.intersection(*baseline.values())
        print(name, "common", len(core), "distinct", len(set.union(*lists.values())),
              "left / entered baseline core", len(common60 - core), len(core - common60))
    print("breaches", int(breaches.sum()), "service-list changes", len(baseline["Service"] - strict))
    print("changes from 60% to 80%", switches)
    fixed = pd.read_csv(FIXED / "observations.csv")
    fixed_scores = pd.read_csv(FIXED / "profile_scores.csv")
    for deadline, plans in fixed.groupby("budget"):
        assert len(plans) == 30 and plans.day_id.is_unique and plans.feasible.all()
        scores = fixed_scores.query("budget == @deadline and target == 'service4_co2'").set_index("day_id")
        flags = plans.set_index("day_id").ens_mwh.gt(cfg["zero_ens_tolerance_mwh"])
        print("fixed day", deadline, "breaches", int(flags.sum()),
              "breaches in service top six", int(flags.loc[sorted(top_cases(scores.score, 6))].sum()))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "text.color": "#263744", "xtick.color": "#263744", "ytick.color": "#263744"}):
        plot(variants, switches)
    write_table(baseline, variants[80], strict)
    check_screening()


if __name__ == "__main__":
    main()
