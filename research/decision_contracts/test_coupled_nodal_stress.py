"""Physical invariants of the nodal dispatch head."""
import numpy as np
import torch

from .coupled_full_distill import case, physical
from .coupled_full_outcome import pack
from .coupled_compiled_baseline import parameters
from .coupled_domain_condition import holdouts
from .coupled_grid import Plan, validate, widths
from .coupled_nodal_decoder import deliver, score
from .coupled_nodal_stress import shear


def test_nodal_decoder_matches_tensor_on_hard_bits():
    rng=np.random.default_rng(328926)
    for g in (case(),holdouts(case())["stress_grid_front"][0]):
        xs=tuple(shear(9308,15))
        nb,nc=widths(g,xs[0])
        b=rng.normal(size=(len(xs),nb))
        k=rng.normal(.5,.4,size=(len(xs),nc))
        for mode in (False,True):
            t=score(g,pack(xs),torch.tensor(b>=0),torch.tensor(k,dtype=torch.float32),mode).numpy()
            qq=[Plan(*deliver(x.demand,x.renewable,x.start_soc,*parameters(g),bb,kb,mode))
                for x,bb,kb in zip(xs,b,k,strict=True)]
            assert all(validate(g,x,q) for x,q in zip(xs,qq,strict=True))
            np.testing.assert_allclose(np.stack([physical(g,q) for q in qq]),t,atol=.07,rtol=0.)


def test_centered_total_matches_reachable_nodal_residual_without_correction():
    g=case()
    nb,nc=widths(g,next(shear(917,1)))
    x=next(shear(299,1))
    b=np.ones(nb)
    a=np.full(nc,.5)
    a[nb:nb+2*x.T]=1.
    q=Plan(*deliver(x.demand,x.renewable,x.start_soc,*parameters(g),b,a,True))
    assert validate(g,x,q)
    assert np.all(q.spill*q.backup<1e-8)
    for z in range(2):
        i=2*z
        u=np.array([p.up for p in g.plants[i:i+2]])
        down=np.array([p.down for p in g.plants[i:i+2]])
        cap=np.array([p.capacity for p in g.plants[i:i+2]])
        old=np.c_[np.zeros(2),q.p[i:i+2,:-1]]
        bounds=np.clip(x.demand[z]-x.renewable[z],np.maximum(0,old-down[:,None]).sum(0),
                       np.minimum(cap[:,None],old+u[:,None]).sum(0))
        np.testing.assert_allclose(q.p[i:i+2].sum(0),bounds,atol=1.e-7)

