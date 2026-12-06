"""Matched candidate pools with explicit singleton counterfactuals."""
import numpy as np


def action_key(bits,controls):
    return bits.tobytes(),controls.tobytes()


def matched_pool(proposals,u,a,budget):
    """Count every constituent in the same budget in both arms of the ablation."""
    a=np.clip(a,0.,1.)
    pool={}
    groups={}
    candidates=list(proposals)
    def put(v,y,kind):
        key=action_key(v,y)
        pool.setdefault(key,(v,y,kind))
        return key
    for v,y,k in candidates:
        if k in ("bit","quantity") and len(pool)<budget//3:
            put(v,y,k)
    for v,y,k in candidates:
        ub=np.flatnonzero(v!=u)
        ab=np.flatnonzero(np.abs(y-a)>1e-10)
        if len(ub)+len(ab)<2:
            continue
        singles=[]
        for j in ub:
            w=u.copy(); w[j]=v[j]
            singles.append((w,a,"bit"))
        for j in ab:
            w=a.copy(); w[j]=y[j]
            singles.append((u,w,"quantity"))
        keys={action_key(*c[:2]) for c in singles}
        joined=action_key(v,y)
        missing=len((keys|{joined})-pool.keys())
        if len(pool)+missing>budget:
            continue
        parts=tuple(put(*c) for c in singles)
        groups[put(v,y,k)]=parts
    for v,y,k in candidates:
        if len(pool)==budget:
            break
        if k in ("bit","quantity"):
            put(v,y,k)
    # Continuous interior probes guarantee a full pool even at saturated logits.
    j=0
    while len(pool)<budget:
        y=a.copy()
        q=j%len(a)
        y[q]=((j+1)*0.6180339887498949)%1
        if abs(a[q]-y[q])>1e-10:
            put(u,y,"quantity")
        j+=1
    return tuple(pool.items()),groups


def contrast_cutoff(baseline,singles):
    """Beat the best measured isolated move, including keeping the incumbent."""
    return min(baseline,min(singles,default=baseline))

