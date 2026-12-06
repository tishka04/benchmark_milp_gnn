from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from .bank import build_candidate_bank, context, make_contract
from .experiment import micro
from .qp import lower_bound, realize_plan, trace
from .scenarios import make_splits, normalize
from .threshold import Network
from .trainer import Config, initialize, step
from .uc import Problem, Scenario, Unit, two_periods


def test_temporal_coalition_and_exact_weight_update():
    m=micro()
    assert list(m["costs"].values())==[160,200,200,140]
    assert m["reference"]["certified"]
    assert m["reference"]["objective"]==140
    assert m["step"]["gain"]==20
    assert m["step"]["changes"]==(0,1)
    assert m["step"]["schedule_after"]==(1,1)
    assert m["step"]["hidden_after"]==(1,)
    assert m["step"]["obligation_ids"]==[("micro","hidden",0)]
    assert m["unchanged_output_weights"]
    np.testing.assert_allclose(m["weights_after"],[[.15,-.05]],atol=1e-7)


def test_reference_matches_all_schedules_on_tiny_uc():
    p=Problem()
    x=Scenario("tiny",(87,31,96),(20,2,7),(122,180,73))
    costs=[p.evaluate_schedule(x,s).cost for s in product((0,1),repeat=6)]
    ref=p.solve_reference(x)
    assert ref.certified and ref.gap==0.
    assert ref.objective==pytest.approx(min(costs))


def test_dispatch_broken_witness_and_startup():
    p,x=two_periods()
    w=p.evaluate_schedule(x,(1,1))
    assert w.startups==((1,0),)
    assert p.validate(x,w)
    assert not p.validate(x,replace(w,startups=((1,1),)))
    assert not p.validate(x,replace(w,cost=w.cost-1))
    assert not p.validate(x,replace(w,imports=(0,1)))


def test_bank_distinct_deterministic_and_context_checked():
    p=Problem()
    sets=make_splits((5,5,5))
    x=sets["train"][0]
    b=build_candidate_bank(p,x,np.random.default_rng(16))
    assert len({c.witness.schedule for c in b})==32
    assert b==build_candidate_bank(p,x,np.random.default_rng(16))
    incumbent=p.evaluate_schedule(x,(0,)*12)
    with pytest.raises(ValueError,match="another scenario or model"):
        make_contract(b[0],incumbent,context(p,sets["validation"][0]))
    with pytest.raises(ValueError,match="another scenario or model"):
        make_contract(b[0],incumbent,context(replace(p,imports=25),x))


def test_replay_conflict_and_no_partial_commit():
    n=Network(np.array([[0.,-.2]]),np.array([[2.,-1.],[2.,-1.]]))
    x=np.array([1.])
    current=trace(n,x)
    result,cost,status=realize_plan(n,current,(1,),(1,1),[("other",current)])
    assert result is None and cost is None and "infeasible" in status
    p,s=two_periods()
    bank=build_candidate_bank(p,s,np.random.default_rng(2),4)
    got,log=step(n,p,s,x,bank,[("other",current)],"full")
    assert got is n and not log["accepted"]
    assert log["rejected"]=={"primal infeasible":2}


def test_lower_bound_and_protected_forward():
    n=Network(np.array([[0.,-.2]]),np.array([[2.,-1.],[2.,-1.]]))
    current=trace(n,np.array([1.]))
    guard=trace(n,np.array([-1.]))
    got,cost,status=realize_plan(n,current,(1,),(1,1),[("guard",guard)])
    assert status=="solved"
    assert got.trace(guard.x)==(guard.h,guard.u)
    assert cost>=lower_bound(n,current,(1,),(1,1),.1)-1e-7


def test_bound_budget_and_strict_hidden_freeze():
    p,s=two_periods()
    n=Network(np.array([[0.,-.2]]),np.array([[2.,-1.],[2.,-1.]]))
    bank=build_candidate_bank(p,s,np.random.default_rng(2),4)
    r,log=step(n,p,s,np.array([1.]),bank,[],"frozen_hidden",Config(qp_budget=1))
    assert log["qp"]==1 and log["accepted"]
    assert r.trace(np.array([1.]))==( (0,), (1,1) )
    np.testing.assert_array_equal(r.first,n.first)


def test_train_only_normalization_and_split_families():
    sets=make_splits((16,8,8))
    groups=[{s.id.rsplit(":",1)[0] for s in v} for v in sets.values()]
    assert all(not a&b for a,b in [(groups[0],groups[1]),(groups[0],groups[2]),(groups[1],groups[2])])
    mu,sig=normalize(sets["train"])
    assert mu.shape==sig.shape==(18,)
    np.testing.assert_allclose(np.mean([(s.features()-mu)/sig for s in sets["train"]],axis=0),0,atol=1e-12)
    n=initialize(1)
    assert len(n.first.ravel())+len(n.second.ravel())==260

