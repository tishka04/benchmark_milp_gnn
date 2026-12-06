"""Instrument the solver-free screened queue; no benchmark timings claimed here."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch

from . import benchmark_native_joint_donor_storage as e
from .benchmark_native_joint_queue_compile import fast_menu
from .benchmark_native_decoder import SL
from .benchmark_native_topology_cache import install


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    net,recipes=e.a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=e.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    acc={}
    counts={}
    def timed(obj,key,tag):
        original=getattr(obj,key)
        def wrapper(*args,**kw):
            t=perf_counter()
            out=original(*args,**kw)
            acc[tag]+=perf_counter()-t
            counts[tag]+=1
            if tag in ("direct","forward","reverse","dr","online") and (tag!="direct" or out[0]):
                v=out[1] if tag=="direct" else (args[0] if tag=="online" else out[0])
                counts[tag+"_zero_residual"]+=int(np.max(v[SL])<1.e-8)
            return out
        setattr(obj,key,wrapper)
    for obj,key,tag in [(e,"prefixes","prefix"),(e,"finish","finish"),(e.a,"verify","audit"),
                         (e.fwd,"direct_prefix","direct"),(e.fwd,"bridge4","forward"),
                         (e.flex,"recharge_later","reverse"),(e.flex,"deferral","dr"),
                         (e,"cover_with_online","online")]:
        timed(obj,key,tag)
    rows=[]
    records=json.loads(opt.cohort.read_bytes())["test"]
    for i,it in enumerate(records):
        for repeat in range(2):
            acc,counts=defaultdict(float),defaultdict(int)
            r=dict(file=it["path"],uuid=it["scenario_id"])
            data,c,memo,p,q=e.prefixes(net,recipes,rank,ck,r,"stacked")
            pref,base,bm=e.pick_prefix(c,memo,p,q,data)
            acc,counts=defaultdict(float),defaultdict(int)
            with install(memo):
                t=perf_counter()
                rd,rb=e.cover.prepare(c,14),e.cover.prepare(c,8)
                menu=fast_menu(c,pref,*rd,False)
                acc["menu"]+=perf_counter()-t
            best=pref
            for act in menu:
                w,*_=e.trial(c,pref,act,rd,rb,False)
                if w[0]<best[0]-e.EPS:best=w
            if best is not pref:e.a.verify(data,c,e.finish(c,best,memo))
        rows.append(dict(uuid=it["scenario_id"],seconds=dict(acc),calls=dict(counts)))
        print(i+1,counts["direct"],counts["forward"],counts["reverse"],counts["dr"],counts["online"],flush=True)
    rep={f"{kind}_{tag}":dict(med=float(median(r[kind].get(tag,0.) for r in rows)),
                            total=float(sum(r[kind].get(tag,0.) for r in rows)))
         for kind in ("seconds","calls") for tag in sorted({k for r in rows for k in r[kind]})}
    (opt.out/"rows.json").write_text(json.dumps(rows,indent=2))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()