"""Report per-family archive coverage with fixed 100-case denominators."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

METHODS = {'highs': 'HiGHS', 'rh': 'RH-MO+LP', 'pipeline': 'Pipeline',
           'jepa': 'JEPA', 'stack': 'Hybrid'}
FAMILIES = {'low_criticality_scenarios': 'Low', 'medium_criticality_scenarios': 'Medium',
            'high_criticality_scenarios': 'High', 'persona_vre_battery_scenarios': 'Battery--VRE',
            'persona_network_operator_scenarios': 'Network operator',
            'persona_mathematician_scenarios': 'Mathematician'}

def real(x):
    return isinstance(x, (float, int)) and math.isfinite(x)

def valid_bound(r):
    u = r['reference_cost']
    if not real(u):
        return None
    if r['reference_certified']:
        return u
    b = r.get('reference_bound')
    return b if real(b) and b <= u + .001 else None

def hit(c, x):
    return real(c) and real(x) and abs(x) > 1 and c <= x + .05 * abs(x) + .001

def main(folder):
    protocol = json.loads((folder / 'protocol.json').read_bytes())
    ids = protocol['ids']
    assert len(set(ids)) == len(ids) == 600
    rows = [json.loads((folder / (uid + '.json')).read_bytes()) for uid in ids]
    out = []
    for f, label in FAMILIES.items():
        cohort = [r for r in rows if r['family'] == f]
        assert len(cohort) == 100
        common = [r for r in cohort if all(r[m]['success'] and real(r[m].get('cost_gap_pct'))
                                            for m in METHODS)]
        for m, name in METHODS.items():
            ret = [r for r in cohort if r[m]['success']]
            served = [r for r in ret if r[m]['ens'] < .001]
            refs = [r for r in ret if real(r[m].get('cost_gap_pct'))]
            bounds = [r for r in ret if real(valid_bound(r)) and abs(valid_bound(r)) > 1]
            inc = [r for r in refs if hit(r[m]['cost'], r['reference_cost'])]
            opt = [r for r in bounds if hit(r[m]['cost'], valid_bound(r))]
            n = dict(family=label, method=name, assigned=len(cohort), returned=len(ret),
                     negligible_ens=len(served), reference_evaluable=len(refs),
                     cost5_reference=len(inc), cost5_reference_and_service=sum(r[m]['ens']<.001 for r in inc),
                     bound_evaluable=len(bounds), cost5_certified=len(opt), common_n=len(common),
                     median_gap_pct_on_common=median([r[m]['cost_gap_pct'] for r in common]) if common else None)
            assert n['cost5_certified'] <= n['cost5_reference']
            out.append(n)
    with (folder / 'coverage_thresholds.csv').open('w', newline='', encoding='utf-8-sig') as file:
        w = csv.DictWriter(file, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(json.dumps(out))

if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out', type=Path, required=True)
    main(a.parse_args().out)
