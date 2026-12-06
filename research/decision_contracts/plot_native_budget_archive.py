"""Plot deadline profiles and coverage for the same 600 archived scenarios."""
import argparse
import csv
import json
from pathlib import Path
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FixedLocator, FixedFormatter
import numpy as np
from .summarize_native_archive_coverage import FAMILIES, METHODS

B = (1, 2, 5, 10, 30, 60, 120)
M = ('highs','rh','pipeline','jepa','stack')
METRICS = {'cost_gap_pct':'Écart de coût à la référence (%)',
           'co2':'Émissions directes (kt CO₂)',
           'ens':'Énergie non servie (MWh)',
           'returned':'Plans valides (% des 100 cas)'}
COLORS = {'highs':'#22739d','rh':'#615875','pipeline':'#a35b14','jepa':'#007b6f','stack':'#b42d56'}
MARKERS = {'highs':'o','rh':'s','pipeline':'^','jepa':'v','stack':'D'}

def stats(out):
    manifest = json.loads((out/'extraction_complete.json').read_bytes())
    ids = manifest['ids']
    assert manifest['budgets']==list(B) and len(ids)==len(set(ids))==600
    all_stats = []
    for b in B:
        group = out/('rows_%03ds' % b)
        data = [json.loads((group/(i+'.json')).read_bytes()) for i in ids]
        for family, label in FAMILIES.items():
            ds = [r for r in data if r['family']==family]
            assert len(ds)==100 and all(r['budget']==b for r in ds)
            for m in M:
                attempted = [r[m] for r in ds if r[m]['status']!='not_observed']
                valid = [a for a in attempted if a.get('success')]
                item = dict(family=label.replace('--','-'), method=m,
                            budget_s=b, n=len(ds), observed=len(attempted),
                            returned=len(valid), under_1kWh_ens=sum(a['ens']<.001 for a in valid))
                for k in ('cost_gap_pct','cost','co2','ens'):
                    v = [a[k] for a in valid if a.get(k) is not None and math.isfinite(a[k])]
                    item[k] = float(np.median(v)) if v else None
                    item[k+'_p90'] = float(np.quantile(v,.9)) if v else None
                all_stats.append(item)
    with (out/'scores_par_famille_et_budget.csv').open('w',newline='',encoding='utf-8-sig') as file:
        w=csv.DictWriter(file,fieldnames=list(all_stats[0]))
        w.writeheader(); w.writerows(all_stats)
    return all_stats

def plot(all_stats,out):
    matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                                'axes.edgecolor':'#c3cad4','text.color':'#192e48',
                                'pdf.fonttype':42})
    figfile=out/'comparaison_par_famille_et_budget.pdf'
    labels=[a.replace('--','-') for a in FAMILIES.values()]
    handles=[plt.Line2D([0],[0],marker=MARKERS[m],color=COLORS[m],
                    linestyle='--' if m=='stack' else '-',
                    label=METHODS[m] if m!='stack' else 'Hybride à chaud') for m in M]
    with PdfPages(figfile,metadata={'Title':'Flexibilité électrique - qualité des plans par budget'}) as pdf:
        for i,label in enumerate(labels,1):
            fig,axs=plt.subplots(2,2,figsize=(10.8,7.85))
            for ax,(k,title) in zip(axs.flat,METRICS.items()):
                for idx,m in enumerate(M):
                    rr=[r for r in all_stats if r['family']==label and r['method']==m]
                    assert [r['budget_s'] for r in rr]==list(B)
                    v=np.asarray([r[k] if r[k] is not None else np.nan for r in rr],dtype=float)
                    if k=='co2':v/=1000.
                    ax.plot(B,v,color=COLORS[m],marker=MARKERS[m],label=m,
                            markerfacecolor='white' if m=='stack' else COLORS[m],
                            markersize=6.2 if m=='stack' else 4.7,
                            linewidth=2.1 if m=='stack' else 1.6,
                            linestyle='--' if m=='stack' else '-',zorder=3+idx)
                if k=='cost_gap_pct':
                    ax.set_yscale('symlog',linthresh=2)
                    ax.axhline(0,color='#9aa5b1',linewidth=.8,zorder=1)
                    ax.axhline(5,color='#9aa5b1',linewidth=.9,linestyle=':',zorder=1)
                elif k=='co2':
                    ax.set_yscale('symlog',linthresh=.1)
                    threshold_padding=.025
                    ax.set_ylim(bottom=-threshold_padding)
                elif k=='ens':
                    ax.set_yscale('symlog',linthresh=1)
                    threshold_padding=.25
                    ax.set_ylim(bottom=-threshold_padding)
                else:
                    ax.set_ylim(-4,105)
                    ax.set_yticks([0,25,50,75,100])
                if k in ('ens', 'co2'):
                    values = [r[k] for r in all_stats if r['family']==label and r[k] is not None]
                    if not any(a > 1e-8 for a in values):
                        ax.set_ylim(-.12, .88)
                        ax.set_yticks([0])
                    else:
                        lo, hi = ax.get_ylim()
                        ax.yaxis.set_major_locator(FixedLocator([t for t in ax.get_yticks() if 0 <= t <= hi]))
                ax.set_xscale('log')
                ax.xaxis.set_major_locator(FixedLocator(B))
                ax.xaxis.set_major_formatter(FixedFormatter([str(b) for b in B]))
                ax.minorticks_off()
                ax.set_xlim(.87,139)
                ax.set_xlabel('Budget (s)',labelpad=3)
                ax.set_title(title,loc='left',fontweight='bold',fontsize=12,pad=8)
                ax.spines[['right','top']].set_visible(False)
                ax.grid(axis='y',alpha=.24,zorder=0)
            fig.text(.073,.94,'FLEXIBILITÉ ÉLECTRIQUE  /  COMPARAISON PAR BUDGET',fontsize=9.5,
                     color='#566882',fontweight='bold')
            fig.text(.073,.875,label,fontsize=25,fontweight='bold')
            fig.text(.936,.89,f'{i:02d} / 06',ha='right',fontsize=11,color='#566882')
            fig.legend(handles=handles,loc='upper left',ncol=5,frameon=False,bbox_to_anchor=(.064,.856),
                       fontsize=10,columnspacing=1.35)
            fig.text(.073,.040,'Médianes des plans valides au budget indiqué ; aucun point sans plan valide. L’hybride ne change pas de plan avec le budget.\n'
                      'Préchargement exclu pour tous. Historiques : jusqu’à la sortie du processus. Hybride : jusqu’au plan audité.\n'
                      'Référence : solution HiGHS en 600 s, pas toujours optimale. Pointillé gris : +5 %. CO₂ direct hors imports.',
                      fontsize=8.5,linespacing=1.45)
            fig.subplots_adjust(left=.085,right=.96,bottom=.15,top=.75,wspace=.31,hspace=.50)
            pdf.savefig(fig)
            if label=='High':
                fig.savefig(out/'comparaison_high_par_budget.png',dpi=180)
            plt.close(fig)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',type=Path,required=True)
    s=a.parse_args()
    plot(stats(s.out),s.out)
