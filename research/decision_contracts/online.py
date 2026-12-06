"""Online candidate generators using a matched recourse-call ceiling."""
from itertools import combinations

import numpy as np

from .bank import Candidate, context


MODES=("online_blocks","online_generic")


def online_bank(problem,x,baseline,mode,budget=32):
    if mode not in MODES or budget<0:
        raise ValueError("Invalid generator mode or budget")
    u=np.array(baseline,dtype=int)
    n=len(u)
    options={}
    def add(a):
        s=tuple(map(int,a))
        if s!=baseline and len(options)<budget:
            options.setdefault(s,None)
    if mode=="online_blocks":
        # Sweep short changes first and share candidates across both units.
        for width in (2,1,3,4,5,6):
            if width>x.T:
                continue
            for j in range(x.T-width+1):
                for i in range(len(problem.units)):
                    indices=slice(i*x.T+j,i*x.T+j+width)
                    for bit in (1,0):
                        a=u.copy(); a[indices]=bit; add(a)
                    if len(options)>=budget:
                        break
                if len(options)>=budget:
                    break
            if len(options)>=budget:
                break
    else:
        # Without resource semantics: flip individual bits, then neighbors
        # on the graph of co-occurrence in the MILP constraints.
        edges=[]
        for i in range(n):
            a=u.copy(); a[i]^=1; add(a)
            if i%x.T+1<x.T:
                edges.append((i,i+1))  # startup linkage
        edges.extend(tuple(t+j*x.T for j in pair)
                     for t in range(x.T)
                     for pair in combinations(range(len(problem.units)),2))
        for edge in edges:
            if len(options)>=budget:
                break
            a=u.copy(); a[list(edge)]^=1; add(a)
        for edge in combinations(range(n),2):
            if len(options)>=budget:
                break
            a=u.copy(); a[list(edge)]^=1; add(a)
    token=context(problem,x)
    return tuple(Candidate(token,problem.evaluate_schedule(x,s)) for s in options)

