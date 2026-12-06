import numpy as np
import pytest

from .coupled_anticipatory import TEMPLATES, NEUTRAL, choose, cycle_states, neutral, scheduled
from .coupled_grid import Profile, validate
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid


def test_forecast_profile_changes_which_hours_shift():
    g=grid()
    demand=np.full((3,24),40.)
    x=Profile("r",demand,np.zeros_like(demand),np.full(3,10.))
    cost=np.full((3,24),45.)
    cost[0,7]=5.
    cost[0,17]=190.
    soc,debt=cycle_states(g,x,cost,.8,.8)
    assert np.argmax(np.diff(soc[0]))==7
    assert np.argmin(np.diff(soc[0]))==17
    assert np.argmax(np.diff(debt[0]))==17
    assert soc[0,-1]==pytest.approx(10.)
    assert debt[0,-1]==0.


def test_joint_template_uses_realized_trajectory_and_preserves_service_accounting():
    g=grid()
    x=scenarios(3,24,1,np.random.SeedSequence(13),"test")[0]
    ctx=neutral(g,x)
    assert scheduled(g,x,ctx,TEMPLATES[NEUTRAL]) is ctx[2]
    q=scheduled(g,x,ctx,(1.,1.,1,.90))
    assert validate(g,x,q)
    assert q.charge.sum()>0. and q.deferred.sum()>0.
    assert np.allclose(q.soc[:,-1],x.start_soc)
    assert np.allclose(q.deferred.sum(axis=1),q.recovered.sum(axis=1))
    assert np.all(np.abs(q.flow)+np.abs(q.reserve_flow)<=17.+1e-8)


def test_selector_respects_predicted_cost_and_service_guards():
    p=np.array([[[1000.,5.,4.],[800.,6.,4.],[900.,4.,3.],[750.,5.,5.]]])
    assert choose(p,0,50.,0.,0.).tolist()==[2]
    assert choose(p,0,150.,0.,0.).tolist()==[0]

def test_direct_anticipatory_residual_recovers_exact_anchor_and_can_change_controls():
    from .coupled_anticipatory_residual import prepare,plan
    from .coupled_grid import slices
    g=grid()
    x=scenarios(3,24,1,np.random.SeedSequence(221),"test")[0]
    ctx=prepare(g,x)
    b,a,q=ctx
    i=np.zeros_like(b)
    neutral_action=np.full_like(a,.5)
    reproduced=plan(g,x,ctx,i,neutral_action)
    assert np.allclose(reproduced.p,q.p)
    assert np.allclose(reproduced.reserve_shortfall,q.reserve_shortfall)
    changed=neutral_action.copy()
    changed[slices(g,x.T)[4].start+3]=0.
    alt=plan(g,x,ctx,i,changed)
    assert validate(g,x,alt)
    assert not np.allclose(alt.flow,q.flow)

def test_fixed_multicycle_reproduces_legal_commitment():
    from .coupled_anticipatory import neutral, scheduled
    from .coupled_grid import commitment
    from .coupled_multicycle import ANCHOR, options_plan
    g=grid()
    for x in scenarios(3,24,3,np.random.SeedSequence(99821),"test"):
        ctx=neutral(g,x)
        bits,_,q0=scheduled(g,x,ctx,ANCHOR,with_controls=True)
        for option in ((1,8,1.),(4,4,.8),(8,8,1.)):
            q=options_plan(g,x,ctx,option,fixed_anchor_commitment=True)
            assert np.array_equal(q.on,q0.on)
            assert np.array_equal(q.on,commitment(g,bits.reshape(q.on.shape)))
            assert validate(g,x,q)


def test_multicycle_inventory_can_shift_repeatedly_without_violating_bounds():
    from .coupled_multicycle import spread_inventory
    price=np.array([5.,70.,4.,80.,5.,90.])
    states=spread_inventory(price,0.,4.,np.full(6,4.),np.full(6,4.),8,False)
    assert states[0]==states[-1]==0.
    assert states.min()>=0. and states.max()<=4.
    assert np.abs(np.diff(states)).max()<=4.
    assert np.maximum(np.diff(states),0.).sum()>4.

def test_verified_comparator_never_trades_service_for_cost():
    from .coupled_learned_scarcity import verified
    anchor=np.array([[100.,2.,3.],[100.,2.,3.],[100.,2.,3.],[100.,2.,3.]])
    proposal=np.array([[90.,1.,3.],[80.,3.,1.],[85.,1.,4.],[110.,1.,1.]])
    chosen=verified(anchor,proposal)
    assert np.array_equal(chosen[0],proposal[0])
    assert np.array_equal(chosen[1:],anchor[1:])

def test_headroom_curve_leaves_start_storage_and_demand_trajectories_fixed():
    from .coupled_reserve_headroom import evaluate,prep
    g=grid()
    x=scenarios(3,24,1,np.random.SeedSequence(19991),"test")[0]
    t=prep(g,x,np.random.default_rng(5507).normal(0.,.55,(9,8)))
    v=evaluate(g,t)
    w=evaluate(g,t,coef=(0.,.10,.06))
    assert np.allclose(v[3:6],w[3:6])

def test_headroom_transfer_curve_uses_same_weights_on_more_zones():
    from .coupled_reserve_headroom import evaluate,prep,stress_profiles,transfer_grid
    g=transfer_grid(5)
    x=next(stress_profiles(g,1,np.random.SeedSequence(19991)))
    t=prep(g,x,np.random.default_rng(5507).normal(0.,.55,(9,8)))
    b=evaluate(g,t)
    w=evaluate(g,t,w=np.full(18,.05))
    assert np.allclose(b[3:6],w[3:6])
