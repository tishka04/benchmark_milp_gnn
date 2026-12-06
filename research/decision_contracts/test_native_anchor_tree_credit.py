"""Check that the all-depth credit uses feasible imports of curtailed renewables."""
import unittest
import numpy as np
from .benchmark_native_anchor_tree_credit import route_credit
from .benchmark_native_decoder import NAMES,DR,T,U,TR,TS,TD,TM,TP,TU,TC,TF,WW,WI


class TreeCredit(unittest.TestCase):
    def test_supply_limited_by_edge_and_thermal_ramp(self):
        x=np.zeros((len(NAMES),3,2));f=np.zeros((2,2))
        st=np.zeros((3,DR+1));st[2,[TC,TM,TR,TS,TD,TP,TU,TF]]=[10,1,3,4,4,6,1,20]
        x[T,2]=[6,6];x[U,2]=1.
        x[WW,1]=[6,0]
        par=np.zeros(13);par[[0,4]]=[1.,10.]
        topo=np.array([[1,0,0,1,2],[2,0,1,1,4],[0,-1,-1,1,10]],dtype=float)
        y,gain_f,g,c=route_credit(x,f,topo,st,par)
        np.testing.assert_allclose(y[T,2],[4,6])
        np.testing.assert_allclose(y[WI,1],[2,0])
        np.testing.assert_allclose(gain_f,[[2,0],[-2,0]])
        self.assertAlmostEqual(c,2.)
        self.assertAlmostEqual(g,60.)


if __name__=="__main__":
    unittest.main()