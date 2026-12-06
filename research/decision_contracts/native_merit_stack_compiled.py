"""Compiled merit arithmetic with identical ordered offers."""
import numpy as np
from numba import njit

EPS=1.e-7

@njit(cache=True)
def clear_compiled(topology,net,lo,hi,prices):
    n,m=lo.shape
    used=lo.copy()
    floor=net+lo.sum(1)
    widths=(hi-lo).ravel()
    flat=prices.ravel()
    # Offer IDs are canonical by (zone, control); one stable global order
    # makes every subtree's economically tied offers match the scalar code.
    order=np.argsort(flat,kind="mergesort")
    rank=np.empty(len(order),dtype=np.int64)
    for k,i in enumerate(order):rank[i]=k
    stack=np.empty((n,n*m),dtype=np.int64)
    length=np.zeros(n,dtype=np.int64)
    for z in range(n):
        for k in range(m):
            ii=z*m+k
            if widths[ii]>EPS:
                stack[z,length[z]]=ii
                length[z]+=1
    for edge in topology:
        z,p,_,_,cap=edge
        z,p=int(z),int(p)
        lower,upper=(-cap,cap) if p>=0 else (0.,0.)
        ix=stack[z,:length[z]]
        ix=ix[np.argsort(rank[ix])]
        floor_z=floor[z];l=0;r=len(ix)-1
        if floor_z<lower:
            rem=lower-floor_z
            while rem>EPS and l<=r:
                k=ix[l];q=min(rem,widths[k])
                used[k//m,k%m]+=q
                widths[k]-=q;rem-=q
                if widths[k]<=EPS:l+=1
            if rem>1.e-5:return False,used
            floor_z=lower
        if floor_z>upper+1.e-5:return False,used
        mx=floor_z
        for j in range(l,r+1):mx+=widths[ix[j]]
        rem=max(0.,mx-upper)
        while rem>EPS and l<=r:
            k=ix[r];q=min(rem,widths[k]);widths[k]-=q;rem-=q
            if widths[k]<=EPS:r-=1
        if p>=0:
            floor[p]+=floor_z
            for j in range(l,r+1):
                stack[p,length[p]]=ix[j]
                length[p]+=1
    return True,used
