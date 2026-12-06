from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from .coupled_grid import Grid,Plant,Profile,active_limits,decode,grid_case,operating_cost,slices,validate,widths


def profile(z,t):
    return Profile("test",np.full((z,t),40.),np.zeros((z,t)),np.full(z,15.))


def test_random_trajectories_with_no_optimizer():
    rng=np.random.default_rng(42)
    with patch("scipy.optimize.linprog",side_effect=AssertionError), patch("scipy.optimize.milp",side_effect=AssertionError):
        for z,t in ((2,8),(3,24)):
            for mode in (False,True):
                g=grid_case(z,mode); x=profile(z,t)
                n,m=widths(g,x)
                for _ in range(24):
                    q=decode(g,x,rng.integers(0,2,n),rng.uniform(0,1,m))
                    assert validate(g,x,q)
                    np.testing.assert_allclose(q.deferred.sum(1),q.recovered.sum(1),atol=1e-8)


def test_terminal_dr_is_per_zone_and_down_ramp_is_enforced():
    g=grid_case(3,True); x=profile(3,24)
    n,m=widths(g,x); controls=np.full(m,.5)
    controls[slices(g,x.T)[3]]=1.
    q=decode(g,x,np.ones(n),controls)
    assert validate(g,x,q) and q.deferred.sum()>0
    assert active_limits(g,q)["dr_recovery"]>0
    assert np.max(q.debt[:,-1])==0
    unpaid=q.debt.copy(); unpaid[0,-1]=.1; unpaid[1,-1]=-.1
    assert not validate(g,x,replace(q,debt=unpaid))
    bad=q.p.copy(); bad[0,0]=g.plants[0].up+1
    assert not validate(g,x,replace(q,p=bad))
    # High power before an explicit stop must be reduced to the down-ramp ceiling.
    flags=np.ones((g.zones,x.T),int); flags[0,6:]=0
    controls[slices(g,x.T)[0]]=1.
    q=decode(g,x,flags.ravel(),controls)
    assert validate(g,x,q)
    assert q.p[0,5]==pytest.approx(g.plants[0].down) and q.p[0,6]==0.


def test_reserve_and_energy_share_the_same_line():
    g=grid_case(2,True); x=profile(2,8)
    n,m=widths(g,x); a=np.full(m,.5)
    _,_,_,_,flow,res,rflow=slices(g,x.T)
    a[res]=1.
    a[rflow]=1.
    free=decode(g,x,np.ones(n),a)
    assert validate(g,x,free) and np.any(free.reserve_flow>0)
    a[flow]=1.
    saturated=decode(g,x,np.ones(n),a)
    assert validate(g,x,saturated) and np.all(saturated.reserve_flow==0)
    assert not validate(g,x,replace(saturated,reserve_flow=np.ones_like(saturated.reserve_flow)))
    off=decode(g,x,np.zeros(n),a)
    assert np.all(off.reserve==0) and np.all(off.reserve_shortfall>0) and validate(g,x,off)


def test_ramp_and_startup_create_a_true_two_bit_barrier():
    g=Grid(1,(Plant(0,20,10,10,20,0,2000),),(),battery_energy=0,
           dr_cap=0,backup_price=100,reserve_fraction=0,reserve_price=0)
    x=Profile("ramp",np.full((1,2),20.),np.zeros((1,2)),np.zeros(1))
    _,m=widths(g,x)
    a=np.full(m,.5); a[slices(g,2)[0]]=1.
    values=[]
    for bits in [(0,0),(1,0),(0,1),(1,1)]:
        q=decode(g,x,bits,a)
        assert validate(g,x,q)
        values.append(operating_cost(g,q))
    assert values==pytest.approx([4000.,5200.,5200.,3600.])


