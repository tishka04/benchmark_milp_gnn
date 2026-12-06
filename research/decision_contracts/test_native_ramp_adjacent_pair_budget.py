"""Tiny corridor check: a feasible paired shift with no feasible singleton."""
import numpy as np
from .benchmark_native_ramp_adjacent_pair_budget import block_capacity,select
from .benchmark_native_decoder import T,U,N,TM,TR,NC

def main():
    st=np.zeros((1,40))
    st[0,TM]=1.;st[0,TR]=2.;st[0,NC]=8.
    x=np.zeros((30,1,4))
    x[T,0]=[4.,4.,6.,6.];x[U,0]=1.;x[N,0]=[1.,1.,5.,5.]
    f=np.zeros((0,4))
    path=np.array([[0.,-1.,-1.]])
    u=block_capacity(x,f,st,path,0,0,1,2)
    v=block_capacity(x,f,st,path,0,0,2,3)
    w=block_capacity(x,f,st,path,0,0,1,3)
    assert u==v==0. and w==2.,(u,v,w)
    offers=np.zeros((4,2));offers[1,1]=4.
    assert list(select(offers,1,2))==[]
    assert list(select(offers,2,2))==[(1,2)]
    ans=x.copy()
    ans[T,0,1:3]-=w;ans[N,0,1:3]+=w
    assert np.array_equal(ans[T,0]+ans[N,0],x[T,0]+x[N,0])
    assert np.abs(np.diff(ans[T,0])).max()<=2.
    assert np.abs(np.diff(ans[N,0])).max()<=4.
    print("Both singletons blocked; paired feasible, 4 MWh of thermal output displaced.")

if __name__=="__main__":
    main()
