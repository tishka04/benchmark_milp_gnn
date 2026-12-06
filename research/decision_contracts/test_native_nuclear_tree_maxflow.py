"""Independent max-flow check for a single frozen hour of the tree exchange."""
from collections import deque
import numpy as np

from .benchmark_native_decoder import T,U,N,TC,TF,TR,TS,TD,TP,TU,NC,NK
from .benchmark_native_nuclear_thermal_tree import tree_substitution


def max_flow(cap,source,sink):
    f=0.
    while True:
        prev=np.full(len(cap),-1,dtype=int)
        prev[source]=source
        pending=deque([source])
        while pending and prev[sink]<0:
            s=pending.popleft()
            for v in np.flatnonzero(cap[s]>1e-10):
                if prev[v]<0:
                    prev[v]=s
                    pending.append(v)
        if prev[sink]<0:
            return f
        q=sink
        limit=np.inf
        while q!=source:
            p=prev[q];limit=min(limit,cap[p,q]);q=p
        q=sink
        while q!=source:
            p=prev[q];cap[p,q]-=limit;cap[q,p]+=limit;q=p
        f+=limit


def replay(seed=61397,n_cases=1000):
    rng=np.random.default_rng(seed)
    maxerr=0.
    for _ in range(n_cases):
        n=int(rng.integers(2,18))
        top=[]
        cap=np.zeros((n+2,n+2))
        flow=np.zeros((n-1,1))
        # Parents have a higher index; order is leaves to root.
        for j in range(n-1):
            p=int(rng.integers(j+1,n))
            mx=float(rng.uniform(.1,10.))
            flow[j,0]=rng.uniform(-1.,1.)*mx
            sign=float(rng.choice((-1,1)))
            top.append((j,p,j,sign,mx))
            cap[j,p],cap[p,j]=mx-sign*flow[j,0],mx+sign*flow[j,0]
        top.append((n-1,-1,-1,1.,0.))
        x=np.zeros((25,n,1))
        st=np.zeros((n,31))
        supply=rng.uniform(0.,8.,n)
        demand=rng.uniform(0.,8.,n)
        supply[rng.random(n)<.4]=0.
        demand[rng.random(n)<.4]=0.
        st[:,NC]=supply
        st[:,TC]=demand
        st[:,TP]=demand
        st[:,TU]=1.
        st[:,TR]=10.
        st[:,TS]=10.
        st[:,TD]=10.
        st[:,TF]=100.
        st[:,NK]=25.
        x[T,:,0]=demand
        x[U,:,0]=1.
        expected=max_flow(cap.copy(),n,n+1) if False else None
        cap[n,:n]=supply;cap[:n,n+1]=demand
        expected=max_flow(cap,n,n+1)
        for wsp in (False,True):
            y,f,g,served=tree_substitution(x,flow,np.array(top),st,np.array([1.]),wsp)
            maxerr=max(maxerr,abs(served-expected))
            assert abs(served-expected)<=1e-8
            assert np.isclose(y[N,:,0].sum(),expected,atol=1e-8,rtol=0.)
            assert np.isclose(g,75.*expected,atol=1e-7,rtol=0.)
            injection=(y[N,:,0]+y[T,:,0]-demand).copy()
            for j,p,l,sg,mx in top[:-1]:
                assert abs(f[l,0])<=mx+1e-8
                net=sg*(f[l,0]-flow[l,0])
                injection[j]-=net
                injection[p]+=net
            assert np.max(np.abs(injection))<=1e-8
    print(f"{n_cases} independent fixed-hour controls passed; max error {maxerr:.3g}")


if __name__=="__main__":
    replay()
