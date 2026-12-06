"""Generate independent base profiles per split before drawing noisy variants."""
from collections import Counter

import numpy as np

from .uc import Scenario


FAMILIES = ("low", "peak", "sustained", "price", "renewable_break")


def make_splits(sizes, seed=321, variants=2):
    if any(n<1 for n in sizes) or variants<1:
        raise ValueError("Positive sizes and variants required")
    root=np.random.SeedSequence(seed)
    splits={}
    for split,size,ss in zip(("train","validation","test"),sizes,root.spawn(3),strict=True):
        rng=np.random.default_rng(ss)
        result=[]
        for i in range((size+variants-1)//variants):
            family=FAMILIES[i%len(FAMILIES)]
            d=rng.uniform(35,65,6); r=rng.uniform(6,23,6); p=rng.uniform(70,115,6)
            k=int(rng.integers(1,5))
            if family=="low":
                d-=12; r+=18
            elif family=="peak":
                d[k]+=38
            elif family=="sustained":
                d[1:5]+=30
            elif family=="price":
                p[k-1:k+1]+=65
            else:
                d+=20; r[k]+=29
            base=f"{split}:{i}"
            for j in range(variants):
                data=[tuple(np.clip(a+rng.normal(0,s,6),lo,hi))
                      for a,s,lo,hi in [(d,3,20,100),(r,2,0,45),(p,4,70,180)]]
                result.append(Scenario(f"{base}:{j}",*data,family))
                if len(result)==size:
                    break
        splits[split]=tuple(result)
    return splits


def normalize(scenarios):
    X=np.stack([x.features() for x in scenarios])
    s=X.std(axis=0)
    return X.mean(axis=0),np.where(s>1e-9,s,1.)

