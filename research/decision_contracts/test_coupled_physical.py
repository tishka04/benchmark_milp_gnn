import numpy as np
import pytest

from .coupled_grid import Grid,Plant,Profile,decode,slices,widths,validate,operating_cost
from .coupled_physical_pilot import action_bank
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid,reference_commands,evaluate


def test_two_hop_group_crosses_a_verified_physical_barrier():
    g=Grid(3,(Plant(0,100,100,100,30,0,0),Plant(1,20,20,20,10,0,0),
              Plant(2,60,60,60,100,0,0)),((0,1,10.),(1,2,10.)),
           battery_energy=0.,dr_cap=0.,reserve_fraction=0.)
    x=Profile("barrier",np.array([[20.],[20.],[40.]]),np.zeros((3,1)),np.zeros(3))
    n,m=widths(g,x)
    start=slices(g,x.T)[4].start
    costs=[]
    for first,second in ((.5,.5),(1.,.5),(.5,1.),(1.,1.)):
        a=np.full(m,.5)
        a[start:start+2]=first,second
        q=decode(g,x,np.ones(n),a,residual=True)
        assert validate(g,x,q)
        costs.append(operating_cost(g,q))
    assert costs==pytest.approx([4800.,5000.,7000.,4100.])


def test_all_group_constituents_are_scored_and_candidate_budgets_match():
    g=grid()
    x=scenarios(3,24,1,np.random.SeedSequence(13),"bank")[0]
    base=reference_commands(g,x)
    n,m=widths(g,x)
    u=np.zeros(n,dtype=int)
    a=np.full(m,.5)
    q=evaluate(g,x,base,u,a)
    bank,groups=action_bank(g,x,base,u,a,np.random.default_rng(42),q,48)
    vals=dict(bank)
    assert len(bank)==len(vals)==48
    assert groups
    assert all(len(parts)>=2 and set(parts)<=set(vals) and not(set(parts)&set(groups))
               for parts in groups.values())

def test_network_merit_can_schedule_the_two_hop_group():
    from .coupled_network_merit import dispatch_controls
    g=Grid(3,(Plant(0,100,100,100,30,0,0),Plant(1,20,20,20,10,0,0),
              Plant(2,60,60,60,100,0,0)),((0,1,10.),(1,2,10.)),
           battery_energy=0.,dr_cap=0.,reserve_fraction=0.)
    x=Profile("barrier",np.array([[20.],[20.],[40.]]),np.zeros((3,1)),np.zeros(3))
    b=np.ones(3,dtype=int)
    a,p=dispatch_controls(g,x,b)
    q=decode(g,x,b,a,residual=True)
    assert validate(g,x,q)
    assert q.flow[:,0].tolist()==[10.,10.]
    assert operating_cost(g,q)==pytest.approx(4100.)

def test_reserve_transfer_covers_deficit_without_changing_energy():
    from .coupled_network_merit import dispatch_controls,reserve_controls
    g=Grid(2,(Plant(0,40.,40.,40.,30.,0.,0.),Plant(1,20.,20.,20.,39.,0.,0.)),((0,1,1.),),
           battery_energy=0.,dr_cap=0.,reserve_fraction=.1)
    x=Profile("r",np.array([[10.],[20.]]),np.zeros((2,1)),np.zeros(2))
    b=np.ones(2,dtype=int)
    a=np.full(widths(g,x)[1],.5)
    a[slices(g,x.T)[1]]=1.
    q=decode(g,x,b,a,residual=True)
    p=reserve_controls(g,x,b,a)
    assert validate(g,x,p)
    assert np.array_equal(q.flow,p.flow)
    assert p.reserve_flow[0,0]==pytest.approx(1.)
    assert p.reserve_shortfall.sum()==pytest.approx(1.)
    assert q.reserve_shortfall.sum()==pytest.approx(2.)
