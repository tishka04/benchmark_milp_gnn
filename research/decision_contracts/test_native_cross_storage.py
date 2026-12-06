"""Positive control for the shared late-path bottleneck in cross-zone cancellation."""
import unittest
import numpy as np
from research.decision_contracts.benchmark_native_decoder import C,B,P,PD,Q,PQ
from research.decision_contracts.benchmark_native_cross_storage import cancel_between
from research.decision_contracts.test_native_export_contracts import fixture,close


class CrossStorage(unittest.TestCase):
    def test_shared_late_path_does_not_double_count_capacity(self):
        x,_,m,st,par,_,_=fixture()
        x=np.tile(x,(1,2,1));st=np.tile(st,(2,1))
        x[C,0,0]=5.;x[B,0,1]=4.05
        x[PD,1,0]=3.;x[P,1,1]=5.
        f=np.array([[0.,98.]])
        rr=np.array([[[0.,0.,0.],[-1.,0.,0.]],[[1.,0.,0.],[0.,1.,100.]],
                     [[1.,0.,0.],[-1.,0.,0.]],[[0.,0.,0.],[0.,-1.,100.]]])
        ix=np.array([[0,1],[2,3]],np.int64)
        a=cancel_between(x,f,m,st,par,rr,ix,0,False)
        b=cancel_between(x,f,m,st,par,rr,ix,0,True)
        for ia,ib in zip(a,b,strict=True):close(ia,ib)
        moved=2.*.792
        close(a[1][0],[-moved,100.])
        close(a[2][1,1],2.-.81*moved)
        close(a[0][[Q,PQ],:,-1],x[[Q,PQ],:,-1])
        self.assertEqual(a[5],1)


if __name__=="__main__":
    unittest.main()

