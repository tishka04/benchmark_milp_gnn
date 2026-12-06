"""Analytic postprocessing of proposed commitment with no learned or solver labels."""
import numpy as np
from numba import njit
from .benchmark_native_decoder import TM,TR,TS,TD,TP,TU

EPS=1.e-7

@njit(cache=True,inline="always")
def maximum(a,b,programmed):
    # Fixed ReLU cell: pass a and activate b-a, then sum both outputs.
    return a+max(0.,b-a) if programmed else max(a,b)

@njit(cache=True)
def minimum_ramp_trajectory(old,old_on,spare,on,s,programmed):
    # Per-hour candidate power cannot exceed incumbent or consume power
    # unavailable on the exact native routing ledger. For a fixed binary mask
    # the maximum of the lower cones is the componentwise minimal trajectory.
    n=len(old)
    a=np.zeros(n)
    if s[TU]>.5 and on[0]<.5 and s[TP]>s[TD]+EPS:
        return False,old
    for h in range(n):
        if on[h]<.5:
            if old[h]>spare[h]+EPS:return False,old
            continue
        if old_on[h]<.5:return False,old
        p=maximum(s[TM],old[h]-spare[h],programmed)
        if h==0 and s[TU]>.5:
            p=maximum(p,s[TP]-s[TR],programmed)
        if h>0 and on[h-1]>.5:
            p=maximum(p,a[h-1]-s[TR],programmed)
        a[h]=p
    for h in range(n-2,-1,-1):
        if on[h]>.5 and on[h+1]>.5:
            a[h]=maximum(a[h],a[h+1]-s[TR],programmed)
    for h in range(n):
        if on[h]<.5:continue
        ub=old[h]
        previous=s[TU] if h==0 else on[h-1]
        if h==0 and previous>.5:ub=min(ub,s[TP]+s[TR])
        if previous<.5:ub=min(ub,s[TS])
        if h+1<n and on[h+1]<.5:ub=min(ub,s[TD])
        if a[h]>ub+EPS:return False,old
    return True,a
