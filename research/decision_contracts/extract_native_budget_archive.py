"""Reconstruct the archived deadline grid for the frozen six-family replay."""
import argparse
import json
from pathlib import Path
import math
import numpy as np
from research.three_papers.core import campaign, verify, read, record, digest, METHODS
from src.operational_exit.budget_reserve import evaluation_schedule
from src.operational_exit.physics import PHYSICS
from src.milp.defaults import THERMAL

BUDGETS = (1, 2, 5, 10, 30, 60, 120)
RATE = THERMAL.emission_rate_t_per_mwh

def measure(rec, budget, row):
    t = rec.get('exit_s')
    ok = bool(rec['success'] and rec['complete'] and rec['all_processes_exited']
              and not rec['forced'] and rec['returncode'] == 0 and t is not None
              and math.isfinite(t) and t <= budget)
    a = dict(success=ok, seconds=t, status=rec['status'])
    if ok:
        res = rec['result']
        v, d = res['validation'], res['dispatch']
        assert v['valid'] and d['physics'] == PHYSICS
        c, u = v['cost'], row['reference_cost']
        a.update(cost=c, ens=v['ens_mwh'],
                 co2=float(np.sum(d['values']['p_thermal']) * row['dt_hours'] * RATE),
                 cost_gap_pct=100*(c-u)/abs(u) if u is not None and abs(u)>1 else None)
    return a

def main(folder, out):
    out.mkdir(exist_ok=True, parents=True)
    ids = json.loads((folder/'protocol.json').read_bytes())['ids']
    assert len(set(ids)) == len(ids) == 600
    rows = [json.loads((folder/(uid+'.json')).read_bytes()) for uid in ids]
    p = campaign()
    manifest = verify(read(p/'manifest.json'))
    mh = digest(manifest)
    a = record(p/'calibration.json')
    b = record(p/'budget_reserve_amendment.json')
    cases = {c['key']: c for c in manifest['cohort']}
    for r in rows:
        c = cases[r['key']]
        assert (r['uuid'], r['scenario_sha256'], r['family']) == (c['uuid'], c['scenario_sha256'], c['family'])
    lookup = {(i['key'], i['budget'], i['method']): dict(i, manifest_hash=mh)
              for i in evaluation_schedule(manifest,a,b,extra=False) if i['repetition']==0}
    assert len(lookup)==600*len(BUDGETS)*len(METHODS)
    for budget in BUDGETS:
        checkpoints = out / ('rows_%03ds' % budget)
        checkpoints.mkdir(exist_ok=True)
        for j,r in enumerate(rows):
            target = checkpoints/(r['uuid']+'.json')
            if target.exists():
                continue
            row = {k:r[k] for k in ('uuid','family','key','reference_cost','reference_certified')}
            row['budget'] = budget
            for m in METHODS:
                if budget==120:
                    row[m] = r[m]
                else:
                    ident = lookup[r['key'],budget,m]
                    src = record(p/'experiments'/(digest(ident)+'.json'),ident,optional=True)
                    row[m] = measure(src,budget,r) if src else dict(success=False,status='not_observed',seconds=None)
            h = r['stack']
            row['stack'] = dict(h, success=bool(h['success'] and h['seconds']<=budget),
                                status=('valid_return' if h['seconds']<=budget else 'warm_over_budget')
                                if h['success'] else 'failed_audit')
            tmp = target.with_suffix('.tmp')
            tmp.write_text(json.dumps(row,allow_nan=False),encoding='utf-8')
            tmp.replace(target)
            if (j+1)%100==0:
                print(budget,j+1,flush=True)
        assert len(list(checkpoints.glob('*.json')))==600
        print('complete budget',budget,flush=True)
    (out/'extraction_complete.json').write_text(json.dumps(dict(budgets=BUDGETS,ids=ids,manifest_hash=mh)))

if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--archive', type=Path, required=True)
    a.add_argument('--out', type=Path, required=True)
    s = a.parse_args()
    main(s.archive,s.out)
