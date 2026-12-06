import numpy as np
import pytest

from .joint_consensus import Update, choose, propose_updates, select_support, warm_policy
from .joint_dispatch import Grid,features
from .scenarios import make_splits


def test_consensus_corrects_local_preference_and_rejects_one_outlier():
    best_local=Update(0,None,100.,(100.,-1.,-1.,-1.,-1.),"single")
    broad=Update(1,None,80.,(10.,10.,10.,-1.,-1.),"joint")
    one_severe_loss=Update(2,None,75.,(3.,3.,3.,3.,-100.),"joint")
    arms=choose([best_local,broad,one_severe_loss])
    assert arms==dict(local=best_local,local_gate=None,consensus=broad)
    assert choose([])==dict(local=None,local_gate=None,consensus=None)


def test_support_uses_only_distinct_training_bases():
    data=make_splits((20,4,4))
    train=data["train"]
    x=train[0]
    design={s.id:features(s,12.) for group in data.values() for s in group}
    support=select_support(x,train,design,5)
    bases=[s.id.rsplit(":",1)[0] for s in support]
    assert len(set(bases))==5 and x.id.rsplit(":",1)[0] not in bases
    assert all(s in train and s not in data["test"] for s in support)


def test_update_budget_counts_all_lookahead_and_stays_feasible():
    grid=Grid(neutral_centered=True)
    data=make_splits((20,4,4))
    x=data["validation"][0]
    design={s.id:features(s,12.)/100. for group in data.values() for s in group}
    soc={s:12. for s in design}
    support=select_support(x,data["train"],design,5)
    p=warm_policy(7,grid,data["train"],len(design[x.id]))
    arms,meta=propose_updates(p,grid,x,soc,design,support,np.random.default_rng(42),budget=20,shortlist=3)
    assert meta["source_candidates"]==20
    assert meta["evaluations"]==26+6*meta["projected"]
    assert meta["projected"]<=3
    if arms["consensus"]:
        assert arms["consensus"].passes() and arms["consensus"].gain>0
    with pytest.raises(ValueError):
        propose_updates(p,grid,x,soc,design,[x],np.random.default_rng(42))

