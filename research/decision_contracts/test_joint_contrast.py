from unittest.mock import patch

import numpy as np
import pytest

from .joint_contrast import contrast_cutoff,matched_pool
from .joint_dispatch import Grid
from .joint_learning import Policy,proposals,train_step
from .uc import Problem, Scenario, Unit


def test_matched_pool_accounts_for_every_constituent():
    u=np.zeros(12,dtype=int)
    a=np.full(29,.51)
    feed=proposals(6,u,a,np.random.default_rng(42),240,True)
    items,parts=matched_pool(feed,u,a,40)
    actual=dict(items)
    assert len(items)==len(actual)==40
    assert parts
    for key,controls in parts.items():
        assert key in actual and set(controls)<=actual.keys()
        v,y,_=actual[key]
        assert len(controls)==np.count_nonzero(v!=u)+np.count_nonzero(y!=a)
        for k in controls:
            w,z,_=actual[k]
            assert np.count_nonzero(w!=u)+np.count_nonzero(z!=a)==1


def test_cutoff_keeps_incumbent_if_singles_are_worse():
    assert contrast_cutoff(2100.,[3600.,3076.8])==2100.
    assert contrast_cutoff(2100.,[1990.,2050.])==1990.


def test_contrastive_contract_recovers_a_real_joint_improvement():
    grid=Grid(Problem((Unit(20,25,100,1500),)))
    s=Scenario("coalition",(20,20),(20,0),(70,180))
    neutral=np.ones(7); neutral[0]=0
    charge=np.ones(7)
    on=np.array([0,1]); off=np.array([0,0])
    pol=Policy(np.zeros((1,2)),np.c_[np.zeros(2),[-.2,.2]],np.c_[np.zeros(7),neutral])
    items=[(off,neutral,"bit"),(on,charge,"quantity"),(off,charge,"shift_and_switch")]
    with patch(f"{train_step.__module__}.proposals",return_value=iter(items)):
        _,l=train_step(pol,grid,s,0.,np.array([0.]),np.random.default_rng(0),
                       "contrastive",budget=3)
    assert l["accepted"] and l["strict_coalition"]
    assert l["candidate_evaluations"]==3
    assert l["isolated_costs"]==pytest.approx([3600.,3076.8])
    assert l["contrast_margin"]==pytest.approx(147.04)

