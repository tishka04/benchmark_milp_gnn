from dataclasses import replace

import numpy as np
import pytest

from .coupled_grid import Grid,Plant,Profile,decode,slices,validate,widths,operating_cost
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid,reference_commands,evaluate


def test_neutral_residual_dispatch_is_merit_order():
    g=Grid(1,(Plant(0,40.,40.,40.,30.,0.,0.),Plant(0,30.,30.,30.,80.,0.,0.)),(),
           battery_energy=0.,dr_cap=0.,reserve_fraction=0.)
    x=Profile("merit",np.array([[45.,60.,15.]]),np.full((1,3),5.),np.array([0.]))
    n,m=widths(g,x)
    a=np.full(m,.5)
    a[slices(g,x.T)[1]]=1.
    q=decode(g,x,np.ones(n),a,residual=True)
    assert validate(g,x,q)
    assert q.p.tolist()==[[40.,40.,10.],[0.,15.,0.]]
    assert q.backup.sum()==pytest.approx(0.)


def test_storage_precharge_recovers_ramp_gap_and_terminal_charge():
    g=Grid(1,(Plant(0,40.,10.,20.,30.,0.,0.),),(),
           battery_energy=10.,battery_power=10.,eta=1.,dr_cap=0.,reserve_fraction=0.)
    x=Profile("precharge",np.array([[10.,10.,30.,10.]]),np.zeros((1,4)),np.array([0.]))
    n,m=widths(g,x)
    a=np.full(m,.5)
    start=slices(g,x.T)[2].start
    q0=decode(g,x,np.ones(n),a,residual=True)
    a[start+1]=1.
    a[start+2]=0.
    q=decode(g,x,np.ones(n),a,residual=True)
    assert validate(g,x,q0) and validate(g,x,q)
    assert q0.backup.sum()==pytest.approx(10.)
    assert q.backup.sum()==pytest.approx(0.)
    assert q.charge.sum()==pytest.approx(10.)
    assert q.soc[0,-1]==pytest.approx(0.)
    assert operating_cost(g,q)<operating_cost(g,q0)


def test_random_actions_validate_on_coupled_grid():
    rng=np.random.default_rng(42)
    for strong in (False,True):
        g=grid(strong)
        for x in scenarios(3,24,10,np.random.SeedSequence(8),"stress"):
            base=reference_commands(g,x)
            n,m=widths(g,x)
            q=evaluate(g,x,base,rng.integers(0,2,n),rng.uniform(-1,2,m))
            assert validate(g,x,q)
