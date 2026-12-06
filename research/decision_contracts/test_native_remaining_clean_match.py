"""Independent integer augmenting-path comparator for signed residual matching."""
from collections import deque
import numpy as np
from .forensic_native_remaining_clean_match import match_upper

def general(a):
    s=len(a)-2;t=len(a)-1;total=0
    while True:
        prev={s:s};q=deque([s])
        while q and t not in prev:
            u=q.popleft()
            for v in range(len(a)):
                if a[u,v] and v not in prev:
                    prev[v]=u;q.append(v)
        if t not in prev:return total
        line=[];k=t
        while k!=s:
            line.append((prev[k],k));k=prev[k]
        v=min(a[i,j] for i,j in line)
        total+=v
        for i,j in line:a[i,j]-=v;a[j,i]+=v

def main():
    rng=np.random.default_rng(317882)
    for rep in range(500):
        n=int(rng.integers(2,20))
        topo=[];a=np.zeros((n+2,n+2),np.int64);flow=[]
        for k in range(n-1):
            p=int(rng.integers(k+1,n))
            cap=int(rng.integers(0,20));sg=int(rng.choice([-1,1]))
            f=int(rng.integers(-cap,cap+1));flow.append(f)
            topo.append([k,p,k,sg,cap])
            a[k,p]=cap-sg*f;a[p,k]=cap+sg*f
        topo.append([n-1,-1,-1,0,0])
        s=rng.integers(0,30,n);t=rng.integers(0,30,n)
        a[n,:n]=s;a[:n,n+1]=t
        got,_=match_upper(np.asarray(flow,dtype=float)[:,None],np.asarray(topo,dtype=float),
                          s.astype(float)[:,None],t.astype(float)[:,None])
        assert got[0]==general(a),(rep,got)
    print("500 exact comparisons passed")

if __name__=="__main__":
    main()