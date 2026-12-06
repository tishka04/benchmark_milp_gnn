"""Positive controls for ramp-closed credit and a budgeted anchor start."""
import unittest
import numpy as np
from .benchmark_native_anchor_carbon_swap import local_credit,root_trial
from .benchmark_native_decoder import NAMES,DR,T,U,V,TR,TS,TD,TM,TP,TU,TC,TF,TK,WW,WI


class AnchorSwap(unittest.TestCase):
    def assert_close(self,a,b):
        np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-10)

    def test_credit_respects_ramps(self):
        x=np.zeros((len(NAMES),2,3))
        st=np.zeros((2,DR+1));st[1,[TC,TM,TR,TS,TD,TP,TU,TF]]=[10,1,2,3,3,6,1,20]
        x[T,1]=[6,6,6];x[U,1]=1.
        x[WW,1]=[10,0,10]
        par=np.zeros(13);par[[0,4]]=[1.,10.]
        y,g,c=local_credit(x,st,par,0)
        self.assert_close(y[T,1],[4,6,4])
        self.assert_close(y[WI,1],[2,0,2])
        self.assert_close(c,4.)
        self.assert_close(g,120.)

    def test_market_interval_under_fuel_budget(self):
        x=np.zeros((len(NAMES),2,3))
        st=np.zeros((2,DR+1));st[0,[TC,TM,TR,TS,TD,TF,TK]]=[10,2,3,4,4,20,10]
        m=np.zeros((3,3));m[0,0]=1.;m[2,0]=1.
        par=np.zeros(13);par[[0,1,2,12]]=[1.,100.,-100.,10.]
        y,n,g,k=root_trial(x,m,st,par,0,10.,False)
        z,o,gg,kk=root_trial(x,m,st,par,0,10.,True)
        for a,b in ((y,z),(n,o),(g,gg),(k,kk)):self.assert_close(a,b)
        self.assert_close(y[T,0].sum(),10.)
        self.assert_close(y[V,0],[1,0,0])
        self.assert_close(n[0,0],0.)
        self.assert_close(g,790.)
        y,n,g,k=root_trial(x,m,st,par,0,1.,False)
        self.assert_close(y,x)
        self.assert_close(n,m)
        self.assert_close(g,0.)


if __name__=="__main__":
    unittest.main()