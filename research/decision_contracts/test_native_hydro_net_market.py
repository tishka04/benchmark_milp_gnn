"""Positive controls for both directions of terminal-neutral reservoir shifting."""
import unittest

import numpy as np

from .benchmark_native_decoder import NAMES,DR,H,HS,HQ,HE,HC
from .benchmark_native_hydro_net_market import move_water


class HydroNetMarket(unittest.TestCase):
    def fixture(self):
        x=np.zeros((len(NAMES),2,2))
        f=np.zeros((1,2))
        m=np.zeros((3,2))
        st=np.zeros((2,DR+1));st[1,HE]=20.;st[1,HC]=10.
        par=np.zeros(13);par[[0,1,2,5,12]]=[1.,100.,-100.,5.,100.]
        topo=np.array([[1,0,0,1,10],[0,-1,-1,1,100]],dtype=float)
        x[HQ,1]=[10.,10.]
        return x,f,m,st,par,topo

    def close(self,a,b):
        np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-10)

    def test_deferred_spill_respects_water_space_and_uses_reverse_market(self):
        v=self.fixture()
        x,f,m,st,_,_=v
        x[HS,1,0]=4.
        st[1,HE]=12.
        f[0,0]=10.
        m[0,1]=1.;m[2,1]=1.
        old=move_water(*v,2,False)
        self.close(old[-1],[0.,0.,0.])
        a=move_water(*v,3,False);b=move_water(*v,3,True)
        for u,w in zip(a,b,strict=True):self.close(u,w)
        self.close(a[0][H,1],[0.,2.])
        self.close(a[0][HQ,1],[12.,10.])
        self.close(a[0][HS,1],[2.,0.])
        self.close(a[2][:,1],[0.,1.,0.])
        self.close(a[-1],[0.,0.,2.])

    def test_advance_respects_floor_and_saturated_edge(self):
        v=self.fixture()
        x,f,m,_,_,_=v
        x[HS,1,1]=4.
        x[HQ,1,0]=3.
        f[0,0]=8.;f[0,1]=10.
        a=move_water(*v,1,False);b=move_water(*v,1,True)
        for u,w in zip(a,b,strict=True):self.close(u,w)
        self.close(a[0][H,1],[2.,0.])
        self.close(a[0][HQ,1],[1.,10.])
        self.close(a[0][HS,1],[0.,2.])
        self.close(a[2][1],[2.,0.])
        self.close(a[-1],[0.,2.,0.])


if __name__=="__main__":
    unittest.main()