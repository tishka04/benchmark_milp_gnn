"""Put a thermal unit on a binding uphill ramp with spill at every hour."""
import unittest
from types import SimpleNamespace
import numpy as np
from .benchmark_native_anchor_tree_credit import route_credit
from .benchmark_native_joint_ramp_credit import joint
from .benchmark_native_decoder import NAMES,DR,T,U,TR,TS,TD,TM,TP,TU,TC,TF,WW,WI


class WholeHorizonRamps(unittest.TestCase):
    def test_synchronized_reduction_releases_sloped_ramp(self):
        x=np.zeros((len(NAMES),2,3));f=np.zeros((1,3))
        st=np.zeros((2,DR+1));st[1,[TC,TM,TR,TS,TD,TP,TU,TF]]=[10,1,2,3,3,6,1,20]
        x[T,1]=[6,8,10];x[U,1]=1.
        x[WW,1]=[12,12,12]
        p=np.zeros(13);p[[0,4]]=[1.,10.]
        topo=np.array([[1,0,0,1,10],[0,-1,-1,1,10]],dtype=float)
        c=SimpleNamespace(st=st,costs=p,topology=topo)
        q=(0.,0.,x,None,f,None)
        y,_,gain,credit,raw=joint(c,q,False)
        z,_,g2,cr2,raw2=joint(c,q,True)
        y0,_,g0,c0=route_credit(x,f,topo,st,p)
        np.testing.assert_allclose(y,z,atol=1.e-10)
        np.testing.assert_allclose([gain,credit,raw],[g2,cr2,raw2],atol=1.e-10)
        np.testing.assert_allclose(y[T,1],[4,2,1],atol=1.e-10)
        np.testing.assert_allclose(y[WI,1],[2,6,9],atol=1.e-10)
        np.testing.assert_allclose(y0[T,1],[6,8,6],atol=1.e-10)
        self.assertAlmostEqual(credit,17.)
        self.assertAlmostEqual(c0,4.)
        self.assertGreater(gain,g0)


if __name__=="__main__":
    unittest.main()