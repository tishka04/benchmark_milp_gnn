import numpy as np
import torch

from .coupled_full_distill import case, encode, teacher
from .coupled_full_outcome import hard_commit, pack, replay, score
from .coupled_grid import commitment, widths
from .coupled_pilot import scenarios


def test_hard_commit_matches_numpy_for_random_inputs():
    g=case()
    rng=np.random.default_rng(625637)
    bits=rng.integers(0,2,(25,len(g.plants),8))
    expected=np.stack([commitment(g,q) for q in bits])
    np.testing.assert_array_equal(hard_commit(g,torch.tensor(bits,dtype=torch.bool)).numpy(),expected)


def test_full_physical_cost_and_gradient():
    g=case()
    xs=scenarios(2,8,7,np.random.SeedSequence(56331),"parity")
    b,c=widths(g,xs[0])
    r=np.random.default_rng(7520)
    bits=torch.tensor(r.integers(0,2,(len(xs),b)),dtype=torch.bool)
    controls=torch.tensor(r.random((len(xs),c)),dtype=torch.float32,requires_grad=True)
    t=score(g,pack(xs),bits,controls)
    exact,on=replay(g,xs,bits,controls.detach())
    np.testing.assert_allclose(t.detach().numpy(),exact,atol=.035,rtol=1.e-6)
    t[:,0].sum().backward()
    assert torch.isfinite(controls.grad).all()
    assert float(controls.grad.norm())>0.
    for x in xs:
        q,m=teacher(g,x)
        encode(g,x,q)

