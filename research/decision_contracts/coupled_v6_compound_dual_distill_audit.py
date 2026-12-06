"""Separate out-of-sample target reachability from one-pass imitation."""
import json
from pathlib import Path
import numpy as np
import torch

from .coupled_v6_compound_dual import refine
from .coupled_v6_compound_local import case, encode, Head, lull, pack, roll_grids, score


def run(root):
    torch.set_num_threads(1)
    g=case(); grids=roll_grids(g); results={}
    for i,seed in enumerate((624029,572663)):
        gg=grids[i]
        ck=torch.load(root/f"v6_compound_dual_{seed}.pt",weights_only=False)
        xs=tuple(lull(seed+19813,96,True))[::3]
        q=pack(xs)
        F,bit,a=encode(gg,xs,ck)
        _,bit_b,b=encode(gg,xs,{**ck,"models":{"floor":ck["models"]["replay"]}})
        assert torch.equal(bit,bit_b)
        av=score(gg,q,bit,a,True); bv=score(gg,q,bit,b,True)
        cap=torch.minimum(av,bv)
        tgt,accepted=refine(gg,q,bit,a,b,cap)
        teacher=score(gg,q,bit,tgt,True)
        res={}
        for name in ("single","dual"):
            head=Head(True); head.load_state_dict(ck["heads"][name])
            with torch.no_grad():
                vv=score(gg,q,bit,a+head(F),True)
            dif=vv[:,:3]-cap[:,:3]
            ok=(dif <= torch.tensor([.01,.0001,.0001])).all(1)
            res[name]=dict(no_worse_all=int(ok.sum()),
                           strict_emergency=int((ok & (dif[:,2]<-.02)).sum()),
                           mean_deltas=dif.mean(0).tolist())
        n=len(xs)
        results[seed]=dict(n=n,reachable=int(accepted.sum()),
                           strictly_reachable=int((accepted & (teacher[:,2]<cap[:,2]-.02)).sum()),
                           teacher_advantage=float((cap[:,2]-teacher[:,2])[accepted].mean()) if accepted.any() else None,
                           models=res)
        print(seed,results[seed],flush=True)
    (root/"v6_compound_dual_distill_audit.json").write_text(json.dumps(results,indent=2),encoding="utf-8")


if __name__=="__main__":
    run(Path(__file__).parent/"results")

