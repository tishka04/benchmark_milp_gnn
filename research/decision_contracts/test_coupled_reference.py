import numpy as np
import pytest

from .coupled_grid import Grid,Plant,Profile,decode,grid_case,validate,widths,operating_cost
from .coupled_reference import solve_reference


def test_reference_solves_two_bit_barrier():
    g=Grid(1,(Plant(0,20,10,10,20,0,2000),),(),battery_energy=0,
           dr_cap=0,backup_price=100,reserve_fraction=0,reserve_price=0)
    x=Profile("ramp",np.full((1,2),20.),np.zeros((1,2)),np.zeros(1))
    r=solve_reference(g,x)
    assert r.gap==pytest.approx(0.)
    assert r.upper==pytest.approx(3600.)
    assert r.lower==pytest.approx(3600.)
    assert validate(g,x,r.plan)


def test_reference_validates_and_bounds_direct_policy():
    g=grid_case(2,True)
    x=Profile("peak",np.array([[22.,24.,32.,23.],[26.,28.,30.,32.]]),
              np.full((2,4),8.),np.full(2,15.))
    n,m=widths(g,x)
    policy=decode(g,x,np.ones(n),np.full(m,.5))
    r=solve_reference(g,x)
    assert validate(g,x,r.plan)
    assert r.upper <= operating_cost(g,policy)+1e-6
    assert r.lower<=r.upper+1e-6


def test_fixed_policy_axes_remain_fixed():
    g=grid_case(2,True)
    x=Profile("conditional",np.array([[22.,24.,32.,23.],[26.,28.,30.,32.]]),
              np.full((2,4),8.),np.full(2,15.))
    n,m=widths(g,x)
    q=decode(g,x,np.ones(n),np.full(m,.60))
    a=solve_reference(g,x,fixed_on=q.on,fixed_flow=q.flow,fixed_reserve_flow=q.reserve_flow)
    b=solve_reference(g,x,fixed_on=q.on)
    c=solve_reference(g,x)
    assert np.array_equal(a.plan.on,q.on)
    assert np.allclose(a.plan.flow,q.flow)
    assert np.allclose(a.plan.reserve_flow,q.reserve_flow)
    assert operating_cost(g,q)+1e-6>=a.upper>=b.lower-1e-6
    assert b.upper>=c.lower-1e-6
    with pytest.raises(ValueError):
        solve_reference(g,x,fixed_on=np.full(q.on.shape,.5))

def test_residual_tracker_respects_ramps_and_reduces_emergency_use():
    from .coupled_dispatch_probe import track_residual
    g=grid_case(2,True)
    x=Profile("tracking",np.array([[22.,24.,32.,23.],[26.,28.,30.,32.]]),
              np.full((2,4),8.),np.full(2,15.))
    n,m=widths(g,x)
    q,alt=track_residual(g,x,np.ones(n),np.full(m,.5))
    assert validate(g,x,alt)
    assert np.array_equal(q.on,alt.on)
    assert np.array_equal(q.flow,alt.flow)
    assert np.max(np.diff(alt.p,axis=1,prepend=0.))<=14.+1e-8
    assert alt.backup.sum() < q.backup.sum()

def test_reserve_diagnostic_preserves_emergency_cap():
    g=grid_case(2,True)
    x=Profile("reserve",np.full((2,4),28.),np.full((2,4),8.),np.full(2,15.))
    n,m=widths(g,x)
    q=decode(g,x,np.ones(n),np.full(m,.45))
    a=solve_reference(g,x,fixed_on=q.on,reserve_first=True,backup_cap=q.backup+1e-8)
    b=solve_reference(g,x,reserve_first=True,backup_cap=q.backup+1e-8)
    assert a.upper == pytest.approx(a.plan.reserve_shortfall.sum())
    assert (a.plan.backup<=q.backup+1e-6).all()
    assert a.upper<=q.reserve_shortfall.sum()+1e-6
    assert b.upper<=a.upper+1e-6

def test_minimum_emergency_with_cost_and_reserve_caps():
    g=grid_case(2,True)
    x=Profile("emergency",np.full((2,4),38.),np.full((2,4),8.),np.full(2,15.))
    base=solve_reference(g,x)
    q=base.plan
    a=solve_reference(g,x,fixed_on=q.on,backup_first=True,
                      cost_cap=1.05*base.upper,reserve_cap=q.reserve_shortfall.sum()+1e-8)
    assert a.status==0
    assert a.upper==pytest.approx(a.plan.backup.sum())
    assert a.plan.reserve_shortfall.sum()<=q.reserve_shortfall.sum()+1e-6
    assert operating_cost(g,a.plan)<=1.05*base.upper+1e-6
    assert a.plan.backup.sum()<=q.backup.sum()+1e-6
