"""Exact segment dynamic program under the same signed clean-replacement envelope."""
import numpy as np
from numba import njit
from .benchmark_native_decoder import TM,TR,TS,TD,TP,TU,TF,TK
from .native_minimum_thermal_trajectory import maximum,minimum_ramp_trajectory

EPS=1.e-7

@njit(cache=True)
def segment(old,old_on,spare,s,dt,programmed):
    H=len(old)
    if not np.any((old_on>.5)&(old<=spare+EPS)):
        ok,p=minimum_ramp_trajectory(old,old_on,spare,old_on,s,programmed)
        return p,old_on.copy()
    # Paths through positions after an off hour. Each arc either contributes
    # one off hour or one contiguous online block plus a following off hour.
    best=np.full(H+1,np.inf)
    before=np.full(H+1,-1)
    right=np.full(H+1,-1)
    result=np.zeros((H+1,H))
    best[0]=0.
    z=np.empty(H)
    power=np.zeros(H)
    on=np.zeros(H)
    for l in range(H):
        if not np.isfinite(best[l]):continue
        was=l==0 and s[TU]>.5
        if old[l]<=spare[l]+EPS and (not was or s[TP]<=s[TD]+EPS):
            if best[l]<best[l+1]-1.e-10:
                best[l+1]=best[l];before[l+1]=l;right[l+1]=l
        if old_on[l]<.5:continue
        for r in range(l+1,H+1):
            if old_on[r-1]<.5:break
            if r<H and old[r]>spare[r]+EPS:continue
            for h in range(l,r):
                q=maximum(s[TM],old[h]-spare[h],programmed)
                if h==l and was:q=maximum(q,s[TP]-s[TR],programmed)
                if h>l:q=maximum(q,z[h-1]-s[TR],programmed)
                z[h]=q
            for h in range(r-2,l-1,-1):
                z[h]=maximum(z[h],z[h+1]-s[TR],programmed)
            limit=min(old[l],(s[TP]+s[TR]) if was else s[TS])
            if z[l]>limit+EPS:continue
            if r<H and z[r-1]>s[TD]+EPS:continue
            bad=False
            for h in range(l+1,r):
                if z[h]>old[h]+EPS:bad=True;break
            if bad:continue
            dst=min(H,r+1)
            money=best[l]+s[TF]*dt*np.sum(z[l:r])+(0. if was else s[TK])
            if money<best[dst]-1.e-10:
                best[dst]=money;before[dst]=l;right[dst]=r
                result[dst,l:r]=z[l:r]
    n=H
    if not np.isfinite(best[n]):
        ok,p=minimum_ramp_trajectory(old,old_on,spare,old_on,s,programmed)
        return p,old_on.copy()
    while n>0:
        l=before[n];r=right[n]
        if r>l:
            power[l:r]=result[n,l:r]
            on[l:r]=1.
        n=l
    return power,on
