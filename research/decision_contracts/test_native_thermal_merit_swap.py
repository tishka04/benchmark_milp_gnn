"""Positive-control route test with ramp and a directional line at its limit."""
import numpy as np

from .benchmark_native_decoder import T,U,TC,TF,TR,TS,TD,TP,TU
from .benchmark_native_thermal_merit_swap import move,order_routes


def test_three_hop_thermal_swap():
    st=np.zeros((4,31))
    for k in (0,3):
        st[k,TC]=10.
        st[k,TP]=5.
        st[k,TU]=1.
        st[k,TR]=3.
        st[k,TS]=10.
        st[k,TD]=10.
    st[0,TF],st[3,TF]=10.,65.
    q=np.zeros((25,4,2))
    q[[T],0,:]=5.
    q[[T],3,:]=5.
    q[[U],0,:]=1.
    q[[U],3,:]=1.
    f=np.array([[0.,0.],[0.,0.],[2.,2.]])
    rr=np.array([[[0.,-1.,-1.],[0.,1.,10.],[1.,-1.,4.],[2.,1.,4.]]])
    ix=np.full((4,4),-1,dtype=np.int64)
    ix[3,0]=0
    target,order=order_routes(st,rr,ix)
    assert np.array_equal(target,[3]) and np.array_equal(order,[0])
    x,flows,gain,mwh,n=move(q,f,st,1.,rr,target,order)
    assert np.array_equal(x[T,0],[7.,7.])
    assert np.array_equal(x[T,3],[3.,3.])
    assert np.array_equal(flows,np.array([[2.,2.],[-2.,-2.],[4.,4.]]))
    assert gain==220. and mwh==4. and n==2
