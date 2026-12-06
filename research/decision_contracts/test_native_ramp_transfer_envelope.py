"""Enumerate integer transfers to verify the whole-day ramp envelope."""
import itertools
from random import Random
import numpy as np
from .benchmark_native_ramp_transfer_envelope import envelope
from .benchmark_native_decoder import T,U,N,TM,TR,TP,TU,NC

def main():
    q=Random(871668)
    worst=0.
    cases=320
    for _ in range(cases):
        st=np.zeros((1,40))
        st[0,TM]=1;st[0,TR]=q.randint(1,3)
        st[0,NC]=8
        st[0,TP]=q.randint(1,6);st[0,TU]=1
        H=4;p=[];n=[]
        for h in range(H):
            old=p[-1] if h else st[0,TP]
            p.append(q.choice([v for v in range(1,7) if abs(v-old)<=st[0,TR]]))
            oldn=n[-1] if h else q.randint(0,8)
            n.append(q.choice([v for v in range(9) if abs(v-oldn)<=4]))
        x=np.zeros((30,1,H));x[T,0]=p;x[U,0]=1;x[N,0]=n
        f=np.zeros((0,H));path=np.array([[0.,-1.,-1.]])
        p=np.array(p);n=np.array(n)
        best=-1
        for seq in itertools.product(*(range(min(u-1,8-v)+1) for u,v in zip(p,n))):
            d=np.array(seq)
            a=p-d;b=n+d
            if abs(a[0]-st[0,TP])>st[0,TR]:continue
            if np.abs(np.diff(a)).max()>st[0,TR]:continue
            if np.abs(np.diff(b)).max()>4:continue
            best=max(best,int(d.sum()))
        a=envelope(x,f,st,path,0,0,1)
        b=envelope(x,f,st,path,0,0,2)
        assert abs(a.sum()-best)<1.e-6
        assert np.array_equal(a,b)
        assert np.abs(np.diff(p-a)).max()<=st[0,TR]+1.e-7
        assert np.abs(np.diff(n+a)).max()<=4+1.e-7
    print(f"{cases} exact optima matched exhaustive integer transfers; arithmetic and fixed cells identical.")
if __name__=="__main__":
    main()
