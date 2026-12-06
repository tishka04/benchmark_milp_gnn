"""Positive control for nonzero storage intents before feasibility projection."""
import unittest
from types import SimpleNamespace
import numpy as np
from research.decision_contracts.benchmark_native_decoder import (
    NAMES,DR,BP,BE,BR,BC,Q,T,U,TM,TF,WW
)
from research.decision_contracts.benchmark_native_signal_flex_budget import new_flex_intent


class FlexibleSignals(unittest.TestCase):
    def test_empty_anchor_gets_charge_and_discharge(self):
        static=np.zeros((1,DR+1))
        static[0,[BP,BE,BR,BC,TM,TF]]=[10.,100.,1.,2.,1.,200.]
        c=SimpleNamespace(st=static,topology=np.array([[0.,-1.,-1.,0.,100.]]),
                          costs=[1.,80.,-100.,1000.,5.,1.,25.,.9,.9,.88,.90,1.,100.])
        q=np.zeros((len(NAMES),1,3))
        q[Q,0]=10.;q[T,0,2]=15.;q[U,0,2]=1.;q[WW,0,0]=20.
        raw=(0.,0.,q,np.zeros((1,3,1)),np.zeros((0,3)),np.zeros((3,3)))
        y=np.zeros((1,3,7),dtype=np.float32)
        a=new_flex_intent(c,raw,y,False)
        b=new_flex_intent(c,raw,y,True)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_allclose(a[0,:,2],[1.,0.,-.81],atol=1.e-7)
        self.assertEqual(np.count_nonzero(y),0)


if __name__=="__main__":
    unittest.main()

