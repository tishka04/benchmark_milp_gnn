"""Time the current hybrid from fresh interpreter to audited process exit."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

def worker(o):
    import math
    import torch
    from . import benchmark_native_best_archive as a
    from .benchmark_native_topology_cache_cold import peak_windows
    r = json.loads((o.archive/(o.uid+'.json')).read_bytes())
    torch.set_num_threads(1)
    start = perf_counter()
    net,recipes = a.d.get_models()
    ck = torch.load(o.checkpoint, weights_only=True)
    rank = a.d.rank_model(); rank.load_state_dict(ck['weights']); rank.eval()
    imported_load_s = perf_counter() - start
    start = perf_counter()
    data,c,q = a.execute(net,recipes,rank,ck,r)
    scores = a.verify(data,c,q)
    plan_s = perf_counter() - start
    for new,old in [('eur','cost'), ('ens','ens'), ('direct_co2_t','co2')]:
        assert math.isclose(scores[new],r['stack'][old],rel_tol=1e-10,abs_tol=.001), (new, scores, r['stack'])
    print(json.dumps(dict(plan_s=plan_s,load_weights_s=imported_load_s,
                          peak_mib=peak_windows()/1024**2)),flush=True)

def main(o):
    if o.uid:
        worker(o)
        return
    from research.three_papers.core import FAMILIES
    o.out.mkdir(exist_ok=True,parents=True)
    proto = json.loads((o.archive/'protocol.json').read_bytes())
    rows = [json.loads((o.archive/(uid+'.json')).read_bytes()) for uid in proto['ids']]
    def key(r):
        return hashlib.sha256(('cold-six-families-v1|'+r['uuid']).encode()).hexdigest()
    selection = [r for f in FAMILIES for r in sorted((p for p in rows if p['family']==f),key=key)[:2]]
    spec = dict(checkpoint=proto['checkpoint_sha256'], ids=[r['uuid'] for r in selection],
                selection='sha256(cold-six-families-v1|uuid), 2 per family; 2 repetitions')
    (o.out/'protocol.json').write_text(json.dumps(spec,indent=2))
    results=[]
    for r in selection:
        uid=r['uuid']
        dst=o.out/(uid+'.json')
        if dst.exists():
            results.append(json.loads(dst.read_bytes()))
            continue
        tests=[]
        for _ in range(2):
            t=perf_counter()
            ch=subprocess.run([sys.executable,'-m',__spec__.name,'--archive',str(o.archive),
                               '--checkpoint',str(o.checkpoint),'--uid',uid],
                               check=True,capture_output=True,text=True,timeout=120,
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            seconds=perf_counter()-t
            tests.append(dict(json.loads(ch.stdout.splitlines()[-1]),fresh_process_s=seconds))
        x=dict(uuid=uid,family=r['family'],archive_warm_s=r['stack']['seconds'],
               observed=tests,median_cold_s=median([t['fresh_process_s'] for t in tests]))
        tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(x));tmp.replace(dst)
        results.append(x)
        print(len(results),r['family'],x['median_cold_s'],flush=True)
    durations=[t['fresh_process_s'] for r in results for t in r['observed']]
    s=dict(n=len(results),runs=len(durations),min_s=min(durations),median_s=median(durations),
           max_s=max(durations),under={str(k):sum(s<=k for s in durations) for k in (1,2,5,10,30,60,120)})
    (o.out/'summary.json').write_text(json.dumps(s,indent=2))
    print(s,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--archive',type=Path,required=True)
    a.add_argument('--checkpoint',type=Path,required=True)
    a.add_argument('--out',type=Path)
    a.add_argument('--uid')
    main(a.parse_args())
