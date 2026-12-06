"""Render the current archive benchmark and export the auditable paired scores."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .benchmark_native_six_families import GROUPS, NAMES
from research.three_papers.core import FAMILIES, METHODS


def main(out):
    report = json.loads((out / 'summary.json').read_bytes())
    assert report['complete'] and report['n'] == 600
    protocol = json.loads((out / 'protocol.json').read_bytes())
    rows = [json.loads((out / (uid + '.json')).read_bytes()) for uid in protocol['ids']]
    assert len({r['uuid'] for r in rows}) == 600
    methods = ('highs', 'rh', 'pipeline', 'jepa', 'stack')
    assert set(methods) == {*METHODS, 'stack'}
    colors = ('#21739c', '#625a72', '#ac681d', '#168275', '#b73453')
    names = {**NAMES, 'stack': 'Hybride actuel'}
    cert = sum(r['reference_certified'] for r in rows)
    by = {(r['label'], r['method']): r for r in report['summary']}
    for label in GROUPS:
        assert all(by[label, m]['n'] == 100 for m in methods)
    spec = [('cost_gap_pct', 'Écart de coût à la référence (%)', 'symlog', 1),
            ('seconds', 'Temps jusqu’au retour (s)', 'log', 1),
            ('ens', 'Énergie non servie (MWh)', 'symlog', 1),
            ('co2', 'Émissions directes (kt CO₂)', 'symlog', .1)]
    plt.rcParams.update({'font.size': 11, 'axes.labelcolor': '#253344',
                         'text.color': '#172b43', 'axes.edgecolor': '#b3bdc8'})
    fig, grid = plt.subplots(2, 2, figsize=(14, 9.5), sharex=True)
    labels = ['Low', 'Medium', 'High', 'Battery–VRE', 'Network\noperator', 'Mathematician']
    x = np.arange(len(labels))
    for ax, (key, title, scale, threshold) in zip(grid.flat, spec):
        for i, (method, color) in enumerate(zip(methods, colors)):
            for j, label in enumerate(GROUPS):
                row = by[label, method]
                v = row[key]
                u = j + (i - 2) * .155
                if key == 'seconds' and row['returned'] == 0:
                    ax.text(u, .02, '0/100', transform=ax.get_xaxis_transform(),
                            ha='center', color=color, fontsize=8, rotation=35)
                if v is None:
                    continue
                if key == 'co2':
                    v /= 1000
                ax.scatter(u, v, s=68 if method == 'stack' else 54, color=color,
                           marker='D' if method == 'stack' else 'o',
                           edgecolor='white', linewidth=.55, zorder=4)
                if key == 'seconds' and row['returned'] < 100:
                    ax.annotate(f"{row['returned']}/100", (u, v), xytext=(0, 7),
                                textcoords='offset points', ha='center', fontsize=8,
                                rotation=40, color=color)
        ax.set_yscale(scale, **({'linthresh': threshold} if scale == 'symlog' else {}))
        if key == 'cost_gap_pct':
            ax.axhline(0, color='#858f9b', linewidth=.9)
            ax.axhline(5, color='#858f9b', linewidth=.8, linestyle=':')
        if key == 'seconds':
            ax.set_ylim(top=350)
        ax.set_title(title, loc='left', fontweight='bold', fontsize=13)
        ax.grid(axis='y', alpha=.23)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlim(-.48, len(labels) - .52)
        ax.set_xticks(x, labels)
        ax.tick_params(axis='x', length=0)
    handles = [plt.Line2D([0], [0], marker='D' if m == 'stack' else 'o',
                          linestyle='None', color=c, label=names[m]) for m, c in zip(methods, colors)]
    fig.legend(handles=handles, loc='upper left', ncol=5, frameon=False, bbox_to_anchor=(.068, .898))
    fig.suptitle('Flexibilité électrique : comparaison sur six familles',
                 x=.077, y=.975, ha='left', fontsize=23, fontweight='bold')
    fig.text(.078, .921, f'600 scénarios identiques à la comparaison précédente. Référence : HiGHS jusqu’à 600 s ({cert}/600 optima prouvés).', fontsize=11)
    fig.text(.078, .043, 'Médianes des plans valides. Une fraction indique les retours sur 100 ; sans fraction : 100/100. Les sous-ensembles de cas réussis diffèrent.\n'
             'Préchargement exclu pour tous. Hybride : jusqu’au plan audité. Autres : jusqu’à la sortie du processus (120 s). CO₂ hors imports.\n'
             'Pointillé : repère de 5 % par rapport à la solution HiGHS de référence, pas à l’optimum quand celui-ci n’est pas prouvé.', fontsize=9, linespacing=1.5)
    fig.subplots_adjust(left=.079, right=.985, bottom=.15, top=.818, hspace=.23, wspace=.23)
    fig.savefig(out / 'comparaison_six_familles_actualisee.png', dpi=180, bbox_inches='tight', pad_inches=.18)
    fig.savefig(out / 'comparaison_six_familles_actualisee.pdf', bbox_inches='tight', pad_inches=.18)
    labels_by_family = dict(zip(FAMILIES, GROUPS))
    with (out / 'scores_six_familles_actualises.csv').open('w', encoding='utf-8-sig', newline='') as f:
        fields = ['scenario_id','family','method','success','status','reference_cost_eur',
                  'reference_optimal','cost_eur','cost_gap_pct','seconds','ens_mwh','direct_co2_t']
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            for m in methods:
                a = r[m]
                w.writerow(dict(scenario_id=r['uuid'],family=labels_by_family[r['family']],method=names[m],
                                success=a['success'],status=a.get('status','valid_return' if a['success'] else 'failed_audit'),
                                reference_cost_eur=r['reference_cost'],reference_optimal=r['reference_certified'],
                                cost_eur=a.get('cost'),cost_gap_pct=a.get('cost_gap_pct'),
                                seconds=a.get('seconds'),ens_mwh=a.get('ens'),direct_co2_t=a.get('co2')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)