"""Common deadlines for programmed, corrected, direct learned and arithmetic plans."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .coupled_full_distill import Network, case, encode, features, physical
from .coupled_full_distill_timing import deterministic, stats
from .coupled_grid import decode, validate, widths
from .coupled_pilot import scenarios
from .wsp_compiled import compile_weights
from .wsp_exact_thermal import programmed_plan, write_thermal
from .wsp_learned_correction import Adapter


def run(seed,learned_path,adapter_path,out,n=64,r=5):
    torch.set_num_threads(1)
    g=case();t=8
    test=scenarios(g.zones,t,n,np.random.SeedSequence(seed),"comparison")
    head=compile_weights(g,t);th=write_thermal(g,t)
    ec=torch.load(learned_path/"model.pt",weights_only=False) # own checkpoint
    ac=torch.load(adapter_path/"model.pt",weights_only=False) # own checkpoint
    nb,nc=widths(g,test[0])
    whole=Network(len(ec["mu"]),nb,nc)
    whole.load_state_dict(ec["models"]["outcome"])
    adapt=Adapter(len(ac["mu"]),nb,nc)
    adapt.load_state_dict(ac["adapter"])
    whole.eval();adapt.eval()
    def raw(x):
        return programmed_plan(g,x,head,th)
    def corrected(x):
        a,b,_=encode(g,x,raw(x),verify=False)
        fx=(features([x])[0]-ac["mu"])/ac["sd"]
        inp=torch.from_numpy(np.r_[fx,2*a-1,b].astype(np.float32))
        with torch.no_grad():
            bits,ctrl=adapt(inp)
        return decode(g,x,(bits.numpy()>=0).astype(int),ctrl.numpy().astype(float))
    def direct(x):
        return whole.plan(g,x,torch.from_numpy((features([x])[0]-ec["mu"])/ec["sd"]))
    names=("rule","programmed","hybrid","direct")
    def measure(x):
        def do(name):
            if name=="rule":
                return deterministic(g,x)
            start=perf_counter_ns()
            q={"programmed":raw,"hybrid":corrected,"direct":direct}[name](x)
            return [((perf_counter_ns()-start)/1.e6,q)]
        date=[]
        for i in range(r):
            row={}
            for j in range(len(names)):
                name=names[(i+j)%len(names)]
                q=do(name)
                if i==0 and not all(validate(g,x,p) for _,p in q):
                    raise AssertionError("Invalid plan")
                row[name]=[(t,physical(g,p).tolist()) for t,p in q]
            date.append(row)
        return date
    for x in test[:3]:
        measure(x)
    rows=[measure(x) for x in test]
    vals=np.array([[d[0][name][0][1] for name in names[1:]] for d in rows])
    result=dict(seed=seed,n=n,repeats=r,mean_full=dict(zip(names[1:],vals.mean(0).tolist())),
                **stats(rows,names),days=rows)
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="days"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--learned",type=Path,required=True)
    p.add_argument("--adapter",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run(a.seed,a.learned,a.adapter,a.out)

