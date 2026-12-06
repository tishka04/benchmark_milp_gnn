"""Separate interpreter preload, first scenario, and shutdown using a READY handshake."""
import argparse
import hashlib
import json
from pathlib import Path
import math
from statistics import median
import subprocess
import sys
from time import perf_counter

def worker(o):
    import torch
    from . import benchmark_native_best_archive as a
    from research.three_papers.core import sha
    torch.set_num_threads(1)
    net,recipes = a.d.get_models()
    ck = torch.load(o.checkpoint, weights_only=True)
    rank = a.d.rank_model(); rank.load_state_dict(ck['weights']); rank.eval()
    print('READY',flush=True)
    uid = sys.stdin.readline().strip()
    start = perf_counter()
    r = json.loads((o.archive/(uid+'.json')).read_bytes())
    assert sha(Path(r['file']))==r['scenario_sha256']
    data,c,q = a.execute(net,recipes,rank,ck,r)
    scores = a.verify(data,c,q)
    metrics = {}
    for new,old in [('eur','cost'), ('ens','ens'), ('direct_co2_t','co2')]:
        assert math.isclose(scores[new],r['stack'][old],rel_tol=1e-10,abs_tol=.001)
        metrics[new]=scores[new]
    print(json.dumps(dict(metrics,plan_s=perf_counter()-start)),flush=True)

def main(o):
    if o.worker:
        worker(o)
        return
    o.out.mkdir(exist_ok=True,parents=True)
    ids = json.loads((o.selection/'protocol.json').read_bytes())['ids']
    for uid in ids:
        dst=o.out/(uid+'.json')
        if dst.exists():
            continue
        r = json.loads((o.archive/(uid+'.json')).read_bytes())
        t = perf_counter()
        args=[sys.executable,'-m',__spec__.name,'--archive',str(o.archive),
              '--checkpoint',str(o.checkpoint),'--worker']
        with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                              text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as ch:
            first = ch.stdout.readline().strip()
            if first!='READY':
                ch.kill();ch.wait()
                raise RuntimeError(f'Expected READY, got {first}')
            ready = perf_counter()
            ch.stdin.write(uid+'\n'); ch.stdin.flush()
            tail,_=ch.communicate(timeout=120)
            finish=perf_counter()
            assert ch.returncode==0
        scores=json.loads(tail.splitlines()[-1])
        result=dict(uid=uid,family=r['family'],preload_s=ready-t,
                    ready_exit_s=finish-ready,**scores)
        tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(dst)
        print(uid,result['preload_s'],result['ready_exit_s'],result['plan_s'],flush=True)
    rows=[json.loads((o.out/(uid+'.json')).read_bytes()) for uid in ids]
    summary={k:dict(min=min(r[k] for r in rows),med=median(r[k] for r in rows),max=max(r[k] for r in rows))
             for k in ('preload_s','ready_exit_s','plan_s')}
    summary.update(n=len(rows),within={b:sum(r['ready_exit_s']<=b for r in rows)
                                      for b in (1,2,5,10,30,60,120)})
    (o.out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--archive',type=Path,required=True)
    a.add_argument('--checkpoint',type=Path,required=True)
    a.add_argument('--selection',type=Path)
    a.add_argument('--out',type=Path)
    a.add_argument('--worker',action='store_true')
    main(a.parse_args())
