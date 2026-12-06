from unittest.mock import patch

import numpy as np
import pytest

from .joint_ablation import MODES,evaluate_modes,statistics
from .joint_consensus import select_support,warm_policy
from .joint_dispatch import Grid,features
from .scenarios import make_splits


def test_equal_source_budget_and_masked_pool():
    grid=Grid(neutral_centered=True)
    split=make_splits((20,4,4))
    train=split["train"]
    s=split["validation"][0]
    x={q.id:features(q,12.)/100. for cases in split.values() for q in cases}
    soc=dict.fromkeys(x,12.)
    pol=warm_policy(81,grid,train,len(x[s.id]))
    eligible=select_support(s,train,x,5)
    with patch("scipy.optimize.linprog",side_effect=AssertionError), patch("scipy.optimize.milp",side_effect=AssertionError):
        arms=evaluate_modes(pol,grid,s,soc,x,eligible,921)
    assert all(arms[m][1]["source_candidates"]==40 for m in MODES)
    assert arms["mixed"][1]["source_joint_candidates"]==arms["masked"][1]["source_joint_candidates"]>0
    assert arms["masked"][1]["joint_candidates"]==arms["isolated"][1]["source_joint_candidates"]==0
    for m in ("masked","isolated"):
        a=arms[m][0]["consensus"]
        assert a is None or a.kind=="single"
    assert all(tuple(arms[m][1]["supporting_ids"])==tuple(q.id for q in eligible) for m in MODES)


def test_paired_statistics_positive_savings_mean_better_mixed():
    def arm(cost):
        return dict(cost=cost,emergency=0,updates=10,joint_updates=0,evaluations=100,train_s=1.)
    s=statistics([dict(arms=dict(isolated=arm(120),mixed=arm(110),masked=arm(117))),
                  dict(arms=dict(isolated=arm(100),mixed=arm(105),masked=arm(109)))])
    assert s["mixed_wins"]==s["isolated_wins"]==1
    assert s["savings_eur"]==pytest.approx(2.5)

