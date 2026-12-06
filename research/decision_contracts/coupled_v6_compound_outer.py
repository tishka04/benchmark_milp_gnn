"""Predefined out-of-family validation for a frozen local correction policy.

Do not use the cases here to select losses, gates, epochs, or architectures.
"""
import argparse
from pathlib import Path
import numpy as np
import torch

from .coupled_v6_compound_local import case, evaluate, mutate, profiles
from .coupled_grid import Profile


def heldout(g, index, n):
    if index not in (0,1):
        raise ValueError("two fixed outer cohorts")
    grid=mutate(g,(
        [[.86,.51,.77,1.10],[.92,.68,.85,1.06],[.81,.59,.65,1.15],
         [.93,.63,.88,1.06],[.48,1.94,1.,1.]],
        [[.82,.64,.65,1.08],[.96,.61,.83,1.12],[.90,.69,.76,1.06],
         [.88,.51,.71,1.18],[.66,1.62,1.,1.]],
    )[index])
    seed=(6013117,1668943)[index]
    return [
        ("compound",grid,tuple(family(seed,n,index,True))),
        ("severe",grid,tuple(family(seed+773,n,index,False))),
        ("normal",g,profiles(seed+281,n,"normal")),
    ]


def family(seed,n,index,compound):
    rng=np.random.default_rng(seed)
    t=np.arange(8.)
    for j in range(n):
        d=rng.uniform(47.,66.,(2,1))+rng.normal(0.,2.4,(2,8))
        r=rng.uniform(3.,9.,(2,1))+rng.uniform(8.,20.,(2,1))*np.maximum(0.,np.sin(np.pi*t/8.))
        if index==0:
            # Alternating early and late local cold fronts plus concurrent,
            # zonally correlated wind loss.
            z=int(rng.integers(2))
            onset=rng.uniform(.8,2.4)
            first=np.exp(-.5*((t-onset)/rng.uniform(.7,1.5))**2)
            second=np.exp(-.5*((t-onset-rng.uniform(2.4,4.0))/rng.uniform(.7,1.6))**2)
            d[z]+=rng.uniform(12.,23.)*first
            d[1-z]+=rng.uniform(13.,24.)*second
            r*=rng.uniform(.41,.70,(2,1))
            if compound:
                a=rng.uniform(.48,.82)
                r*=np.maximum(.10,1.-a*(.38*first+.85*second))
                d[z]+=rng.uniform(9.,19.)*second
                d[1-z]+=rng.uniform(8.,16.)*first
        else:
            # Multi-hour industrial demand plateau, then a late evening
            # rebound plus a renewable ramp-down whose onset varies.
            z=int(rng.integers(2))
            left=rng.uniform(1.,3.)
            right=rng.uniform(4.5,6.6)
            plateau=np.minimum(((t-left)/.8).clip(0,1),((right-t)/.8).clip(0,1))
            d[z]+=rng.uniform(12.,26.)*plateau
            d[1-z]+=rng.uniform(7.,18.)*plateau
            r*=rng.uniform(.34,.69,(2,1))
            if compound:
                ramp=((t-rng.uniform(2.1,4.5))/rng.uniform(1.1,2.4)).clip(0,1)
                r*=1.-rng.uniform(.42,.93,(2,1))*ramp
                d+=rng.uniform(8.,16.,(2,1))*np.maximum(0.,1.-abs(t-rng.uniform(5.1,7.3))/1.6)
        yield Profile(f"outer:{index}:{j}",d.clip(15),r.clip(0),rng.uniform(2.,28.,2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cohort",type=int,choices=(0,1),required=True)
    p.add_argument("--n",type=int,default=128)
    a=p.parse_args()
    torch.set_num_threads(1)
    ck=torch.load(a.weights,weights_only=False)
    evaluate(ck,a.out,902119+a.cohort,a.n,False,cases=heldout(case(),a.cohort,a.n))

