"""Test physics and numeric replay of the direct, fixed-flow trajectory pilot."""
import numpy as np
import pytest
import torch

from .coupled_direct_trajectory import (Policy, checks, evaluate, features, fixed,
                                        pack, states, tensor_score)
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid
from .coupled_reserve_headroom import transfer_grid, stress_profiles


@pytest.mark.parametrize("zones",[3,5])
def test_direct_trajectory_replay(zones):
    torch.set_num_threads(2)
    torch.manual_seed(289)
    seed=np.random.SeedSequence(611983)
    g=grid() if zones==3 else transfer_grid(zones)
    xs=list(scenarios(3,24,4,seed,"checks") if zones==3 else stress_profiles(g,4,seed))
    b=pack(g,xs,(1,8,1.))
    checks(g,b)
    action=(torch.rand((*b["demand"].shape,2))*2.-1.).requires_grad_()
    s,h=states(g,b,action)
    torch.testing.assert_close(s[:,:,-1],b["start"])
    torch.testing.assert_close(h[:,:,-1],torch.zeros_like(b["start"]))
    t=tensor_score(g,b,s,h)
    t[:,0].sum().backward()
    assert torch.isfinite(action.grad).all() and action.grad.norm().item()>0
    exact=evaluate(g,b,s.detach().numpy(),h.detach().numpy())
    score=t.detach().numpy()
    score[:,0]+=fixed(g,b)
    np.testing.assert_allclose(score,exact,rtol=1e-6,atol=.035)
    assert features(g,b).shape==(4,zones,24,15)
    assert Policy()(features(g,b)).shape==action.shape

