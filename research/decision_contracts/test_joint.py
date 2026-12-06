from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from .joint_dispatch import Grid, decode, dimensions, evaluate, features
from .joint_learning import initialize, proposals, train_step
from .joint_reference import reference
from .scenarios import make_splits
from .uc import Problem, Scenario, Unit


def test_decoder_random_outputs_no_solver():
    grid=Grid()
    rng=np.random.default_rng(42)
    with patch("scipy.optimize.linprog",side_effect=AssertionError), patch("scipy.optimize.milp",side_effect=AssertionError):
        for s in make_splits((8,8,8))["train"]:
            n,m=dimensions(grid,s)
            for _ in range(30):
                initial=float(rng.uniform(0,30))
                q=decode(grid,s,initial,rng.integers(0,2,n),rng.normal(size=m))
                ok,cost=evaluate(grid,s,initial,q)
                assert ok and cost>=0
                assert q.soc[0]==q.soc[-1]
                broken=replace(q,soc=q.soc+2.)
                assert not evaluate(grid,s,initial,broken)[0]


def test_battery_reference_is_independent_and_improves_two_hours():
    s=Scenario("arbitrage",(20,20),(0,0),(70,180))
    g=Grid(Problem((Unit(50,250,0,500),)))
    r,p=reference(g,s,0.,return_plan=True)
    assert r.certified and evaluate(g,s,0.,p)[1]==pytest.approx(r.objective)
    assert p.discharge.sum()>0
    n,m=dimensions(g,s)
    assert r.objective<evaluate(g,s,0.,decode(g,s,0.,np.ones(n),np.full(m,.5)))[1]


def test_equal_ceiling_and_joint_candidates():
    u=np.zeros(12,dtype=int)
    a=np.full(29,.51)
    for joint in (False,True):
        cs=list(proposals(6,u,a,np.random.default_rng(91),32,joint))
        assert len(cs)==32
        assert any(k not in ("bit","quantity") for _,_,k in cs)==joint
        assert len({(x.tobytes(),y.tobytes()) for x,y,_ in cs})==32


def test_joint_step_learns_without_optimizer():
    grid=Grid()
    s=make_splits((8,8,8))["train"][3]
    n,m=dimensions(grid,s)
    x=features(s,10.)/100.
    init=initialize(94,len(x),n,m)
    with patch("scipy.optimize.milp",side_effect=AssertionError), patch("scipy.optimize.linprog",side_effect=AssertionError), patch("osqp.OSQP",side_effect=AssertionError):
        updated,log=train_step(init,grid,s,10.,x,np.random.default_rng(92),"contracts")
        valid,cost=evaluate(grid,s,10.,updated.predict(grid,s,10.,x))
    assert log["accepted"] and log["after"]<log["before"]
    assert valid and cost==pytest.approx(log["after"])



def test_storage_and_switch_joint_gain_beats_both_components():
    g=Grid(Problem((Unit(20,25,100,1500),)))
    s=Scenario("coalition",(20,20),(20,0),(70,180))
    n,m=dimensions(g,s)
    neutral=np.ones(m)
    neutral[0]=0
    charge=np.ones(m)
    def score(bits,actions):
        ok,cost=evaluate(g,s,0.,decode(g,s,0.,bits,actions))
        assert ok
        return cost
    incumbent=score([0,1],neutral)
    switch_only=score([0,0],neutral)
    storage_only=score([0,1],charge)
    joint=score([0,0],charge)
    assert incumbent==pytest.approx(2100)
    assert switch_only==pytest.approx(3600.)
    assert storage_only==pytest.approx(3076.8)
    assert joint==pytest.approx(1952.96)
    assert joint < incumbent < min(switch_only,storage_only)
