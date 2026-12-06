"""Counterfactual diagnosis: swap one block of outputs, not an inference policy."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from .coupled_domain_condition import profiles, holdouts, vec
from .coupled_full_distill import Network, case, encode, features, physical
from .coupled_grid import decode, slices, validate, widths
from .coupled_compiled_baseline import parameters, proposals, trace

def run(result,checkpoint):
    torch.set_num_threads(1)
    cfg=json.loads(Path(result).read_text(encoding="utf-8"))
    ck=torch.load(checkpoint,weights_only=False) # own checkpoint
    rng=np.random.SeedSequence(cfg["seed"]).generate_state(40)
    ret={}
    grid=case()
    mask="masked"
    opts=proposals()
    for tag,(g,kind) in holdouts(grid).items():
        if kind!="front":
            continue
        xs=profiles(int(rng[32]),cfg["ntest"],kind)
        pp=parameters(g)
        nb,nc=widths(g,xs[0])
        b0,b1,b2,b3,b4,b5,b6=slices(g,xs[0].T)
        blocks={"dispatch":[b0,b1],"flex":[b2,b3],"ties":[b4],"reserve":[b5,b6]}
        checks={}
        for name,state in ck["models"].items():
            data=[]
            a=vec(g)
            model=Network(len(ck["mu"]),nb,nc)
            model.load_state_dict(state)
            xx=np.column_stack((features(xs),np.tile(a,(len(xs),1))))
            xx=(xx-ck["mu"])/ck["sd"]
            if name==mask:
                xx[:,-len(a):]=0
            with torch.no_grad():
                bits,ct=model(torch.from_numpy(xx))
            for x,b,c in zip(xs,(bits.numpy()>=0).astype(int),ct.numpy(),strict=True):
                qm=trace(g,x,opts,pp)[-1][3][1]
                bm,cm,_=encode(g,x,qm)
                baseline=physical(g,qm)
                checks0={}
                def v(bb,cc):
                    q=decode(g,x,bb,cc)
                    assert validate(g,x,q)
                    return physical(g,q)
                prediction=v(b,c)
                checks0["base_rule"]=baseline
                checks0["base_net"]=prediction
                checks0["rule_bits_in_net"]=v(bm,c)-prediction
                checks0["net_bits_in_rule"]=v(b,cm)-baseline
                for field,cols in blocks.items():
                    new=c.copy()
                    back=cm.copy()
                    for col in cols:
                        new[col]=cm[col]
                        back[col]=c[col]
                    checks0[f"rule_{field}_in_net"]=v(b,new)-prediction
                    checks0[f"net_{field}_in_rule"]=v(bm,back)-baseline
                data.append(checks0)
            checks[name]={k:np.mean([d[k] for d in data],axis=0).tolist() for k in data[0]}
        ret[tag]=checks
    return ret

if __name__=="__main__":
    print(json.dumps(run(*sys.argv[1:]),indent=2))

