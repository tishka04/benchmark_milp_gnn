"""Small positive-control cases for solver-free export contracts."""
import unittest

import numpy as np

from research.decision_contracts.benchmark_native_decoder import (
    NAMES,DR,BP,BE,BR,BC,PP,PE,PR,PC,HE,HC,Q,PQ,DS,DX,DB,C,B,P,PD,H,HQ,WW,WI
)
from research.decision_contracts.benchmark_native_storage_advance_export import advance_discharge
from research.decision_contracts.benchmark_native_storage_cancel_export import cancel_for_export
from research.decision_contracts.benchmark_native_storage_counterflow import cancel_opposed
from research.decision_contracts.benchmark_native_hydro_retime_export import retime_hydro
from research.decision_contracts.benchmark_native_undo_dr_export import undo_export


def fixture():
    x=np.zeros((len(NAMES),1,2))
    f=np.zeros((0,2))
    market=np.zeros((3,2))
    st=np.zeros((1,DR+1))
    st[0,[BP,PP,HC,DR]]=20.
    st[0,[BE,PE,HE]]=100.
    st[0,[BR,PR]]=1.
    st[0,[BC,PC]]=10.
    par=np.array([1.,80.,-100.,1000.,5.,1.,25.,.9,.9,.88,.90,1.,100.])
    rr=np.zeros((1,1,3))
    ix=np.zeros((1,1),np.int64)
    x[[Q,PQ,HQ],0,:]=10.
    return x,f,market,st,par,rr,ix


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-10)


class ExportMoves(unittest.TestCase):
    def run_pair(self,fun,inp,first=True):
        x,f,m,st,par,rr,ix=inp
        a=fun(x,f,m,st,par,rr,ix,0,False)
        b=fun(x,f,m,st,par,rr,ix,0,True)
        for ia,ib in zip(a,b,strict=True):close(ia,ib)
        for state in (Q,PQ,HQ):close(a[0][state,0,-1],x[state,0,-1])
        self.assertGreater(a[5],0)
        self.assertGreater(a[3],0.)
        self.assertGreater(a[2][1,0 if first else 1],0.)
        return a

    def test_existing_discharge_and_cycle_cancellation(self):
        for fun,initial_charge,expected in ((advance_discharge,0.,3.),
                                             (cancel_for_export,5.,3./.81)):
            inp=fixture()
            x=inp[0]
            x[C,0,0]=initial_charge
            x[B,0,1]=5.
            x[WW,0,1]=3.
            a=self.run_pair(fun,inp)
            close(a[2][1,0],expected)
            close(a[0][WI,0,1],3.)
            close(a[0][WW,0,1],0.)

    def test_hydro_retiming(self):
        inp=fixture()
        x=inp[0]
        x[H,0,1]=5.
        x[WW,0,1]=3.
        a=self.run_pair(retime_hydro,inp)
        close(a[0][H,0],[3.,2.])
        close(a[0][HQ,0],[7.,10.])
        close(a[2][1,0],3.)

    def test_cancel_opposed_cycles(self):
        inp=fixture()
        x=inp[0]
        x[C,0,0]=5.;x[PD,0,0]=3.
        x[P,0,1]=5.;x[B,0,1]=4.05
        a=self.run_pair(cancel_opposed,inp,False)
        close(a[0][C,0,0],2.)
        close(a[0][PD,0,0],0.)
        close(a[2][1,1],3./.792-3.*.81)

    def test_remove_deferral_for_export(self):
        x,f,m,st,par,rr,ix=fixture()
        x[DS,0,0]=2.;x[DX,0,1]=2.;x[DB,0,0]=2.
        x[WW,0,0]=3.
        blocks=np.zeros((1,2,1));blocks[0,0,0]=2.
        a=undo_export(x,f,blocks,m,st,par,np.array([20.]),rr,ix,0,False)
        b=undo_export(x,f,blocks,m,st,par,np.array([20.]),rr,ix,0,True)
        for ia,ib in zip(a,b,strict=True):close(ia,ib)
        close(a[0][DS,0,0],.1);close(a[0][DX,0,1],.1)
        close(a[0][DB,0,-1],0.)
        close(a[3][1,1],1.9)


if __name__=="__main__":
    unittest.main()

