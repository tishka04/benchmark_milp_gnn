from unittest.mock import patch

import numpy as np
import pytest

from .joint_dispatch import Grid
from .joint_learning import Policy
from .joint_transfer import force_best, summarize
from .uc import Problem, Scenario, Unit


def test_branches_share_one_pool_and_force_electrically_best():
    u=np.array([0,1])
    v=np.array([1,1])
    a=np.full(7,.5)
    y=a.copy(); y[0]=.8
    weak=a.copy(); weak[0]=.55
    pol=Policy(np.zeros((1,2)),np.c_[np.zeros(2),[-.2,.2]],np.c_[np.zeros(7),a])
    s=Scenario("test",(20,20),(0,0),(70,140))
    model=Grid(Problem((Unit(20,25,100,1500),)))
    def score(grid,s,start,b,c):
        if b[0]:
            return 60. if c[0]>.7 else 75.
        return 85. if c[0]>.7 else (95. if c[0]>.52 else 100.)
    stream=[(u,weak,"quantity"),(v,a,"bit"),(u,y,"quantity"),(v,y,"joint")]
    with patch(f"{force_best.__module__}.checked_cost",side_effect=score) as call:
        chosen,log=force_best(pol,model,s,0.,np.array([0.]),np.random.default_rng(42),4,stream=stream)
    assert log["both"] and log["joint_beats_single"] and not log["strict"]
    assert log["candidate_evaluations"]==4 and call.call_count==7
    assert chosen["single"][1]["local_gain"]==25
    assert chosen["joint"][1]["local_gain"]==40
    assert log["contrast_margin"]==15
    np.testing.assert_array_equal(pol.action(pol.embedding(np.array([0.])))[0],u)
    np.testing.assert_array_equal(pol.continuous[:,-1],a)


def test_paired_metric_does_not_count_each_holdout_as_independent():
    def arm(cost):
        return dict(holdout_cost=cost,holdout_delta=cost-100,
                    local_gain=5,holdout_emergency_delta=0,weight_norm=.1)
    rows=[dict(dataset=1,arms=dict(joint=arm(105),single=arm(110))),
          dict(dataset=2,arms=dict(joint=arm(115),single=arm(100)))]
    z=summarize(rows)
    assert z["pairs"]==2
    assert z["joint_wins"]==1
    assert z["mean_joint_minus_single"]==pytest.approx(5.)

