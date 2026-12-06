"""Diagnostic only: is the refinement gain still accessible on pilot holdouts?"""
import json
from pathlib import Path
import numpy as np
import torch

from .coupled_v6_compound_teacher import (
    case, feat, lull, Network, pack, roll_grids, score, split, teacher, widths,
)


def diagnose(root):
    torch.set_num_threads(1)
    g=roll_grids(case())[1]
    result={}
    for seed, ckid in ((748217,394801),(812953,631095)):
        ck=torch.load(root/f"v6_floor_guard_{ckid}.pt",weights_only=False)
        xs=tuple(lull(seed+19813,32,True))
        X=feat(g,xs,ck); q=pack(xs)
        nb,nc=widths(g,xs[0])
        b=Network(len(ck["mu"]),nb,nc)
        c=Network(len(ck["mu"]),nb,nc)
        b.load_state_dict(split(ck["models"]["floor"],0))
        c.load_state_dict(split(ck["models"]["floor"],1))
        with torch.no_grad():
            bits=b(X)[0]>=0
            raw=c(X)[1]
            base=score(g,q,bits,raw,True)
        target,gain=teacher(g,q,bits,raw,base)
        v=score(g,q,bits,target,True)
        delta=(v-base).detach().numpy()
        result[seed]={"n":len(xs),"positive_emergency_gain":int((gain>.02).sum()),
                      "mean_delta":delta.mean(0).tolist(),
                      "worst_delta":delta.max(0).tolist()}
    (root/"v6_compound_teacher_diagnostic.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))


if __name__=="__main__":
    diagnose(Path(__file__).parent/"results")

