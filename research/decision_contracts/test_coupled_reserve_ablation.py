"""Physical reserve split, exact fixed-action floor, and NumPy/Torch parity."""
import numpy as np
import torch

from .coupled_full_distill import case, physical
from .coupled_full_outcome import pack
from .coupled_compiled_baseline import parameters
from .coupled_domain_condition import holdouts
from .coupled_grid import Plan, validate, widths
from .coupled_reserve_decoder import deliver, score
from .coupled_nodal_decoder import deliver as prior_deliver
from .coupled_reserve_ablation import pulses
from .coupled_nodal_reserve_bound import measure


def test_reserve_decoder_and_floor_match_independent_checker():
    rng=np.random.default_rng(76334)
    for g in (case(),holdouts(case())["stress_grid_front"][0]):
        xs=tuple(pulses(87562,17))
        nb,nc=widths(g,xs[0])
        b=rng.normal(size=(len(xs),nb))
        k=rng.normal(.5,.4,size=(len(xs),nc))
        for mode in (False,True):
            t=score(g,pack(xs),torch.tensor(b>=0),torch.tensor(k,dtype=torch.float32),mode).numpy()
            qq=[Plan(*deliver(x.demand,x.renewable,x.start_soc,*parameters(g),bb,kb,mode))
                for x,bb,kb in zip(xs,b,k,strict=True)]
            assert all(validate(g,x,q) for x,q in zip(xs,qq,strict=True))
            np.testing.assert_allclose(np.stack([physical(g,q) for q in qq]),t[:,:3],atol=.07,rtol=0.)
            np.testing.assert_allclose([measure(g,x,q)[1] for x,q in zip(xs,qq,strict=True)],
                                       t[:,3],atol=1.e-4,rtol=0.)
            for x,bb,kb,q in zip(xs,b,k,qq,strict=True):
                prior=Plan(*prior_deliver(x.demand,x.renewable,x.start_soc,*parameters(g),bb,kb,True))
                for n in ("on","p","flow","soc","debt","backup"):
                    np.testing.assert_allclose(getattr(prior,n),getattr(q,n),atol=1.e-10,rtol=0.)
                if not mode:
                    np.testing.assert_allclose(prior.reserve,q.reserve,atol=1.e-10,rtol=0.)
                    np.testing.assert_allclose(prior.reserve_flow,q.reserve_flow,atol=1.e-10,rtol=0.)


def test_reserve_codesign_matches_compiled_physics():
    rng=np.random.default_rng(9987)
    for g in (case(),holdouts(case())["stress_grid_front"][0]):
        xs=tuple(pulses(87562,17))
        nb,nc=widths(g,xs[0])
        b=rng.normal(size=(len(xs),nb))
        k=rng.normal(.5,.4,size=(len(xs),nc))
        t=score(g,pack(xs),torch.tensor(b>=0),torch.tensor(k,dtype=torch.float32),True,
                co_design=True).numpy()
        qq=[Plan(*deliver(x.demand,x.renewable,x.start_soc,*parameters(g),bb,kb,True,True))
            for x,bb,kb in zip(xs,b,k,strict=True)]
        assert all(validate(g,x,q) for x,q in zip(xs,qq,strict=True))
        np.testing.assert_allclose(np.stack([physical(g,q) for q in qq]),t[:,:3],atol=.07,rtol=0.)
