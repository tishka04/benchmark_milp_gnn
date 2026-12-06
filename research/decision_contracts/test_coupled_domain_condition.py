"""Checks for physical conditioning and the mask-only comparison."""
import numpy as np
import torch

from .coupled_domain_condition import domains, forward, holdouts, profiles, vec, teaching
from .coupled_full_distill import Network, case, features, physical
from .coupled_full_outcome import pack, score
from .coupled_compiled_network import prep
from .coupled_compiled_baseline import parameters, proposals
from .coupled_grid import Plan, validate, widths


def test_holdout_grid_distinct_and_weather_crossed():
    g=case()
    tests=holdouts(g)
    rows=np.stack([vec(gx) for gx in domains(g,123)])
    assert len(np.unique(rows,axis=0))==len(rows)
    for name in ("unseen_grid_normal","unseen_grid_front","stress_grid_front"):
        assert not np.any(np.all(rows==vec(tests[name][0]),axis=1))
    np.testing.assert_array_equal(vec(tests["unseen_grid_normal"][0]),vec(tests["unseen_grid_front"][0]))


def test_compiled_policy_and_training_score_on_rerated_grid():
    gx,_=holdouts(case())["stress_grid_front"]
    xs=profiles(123,6,"front")
    av=vec(gx).astype(float)
    nb,nc=widths(gx,xs[0])
    torch.manual_seed(876)
    mod=Network(features(xs).shape[1]+len(av),nb,nc)
    mu=np.r_[features(xs).mean(0),av*.9]
    sd=np.r_[features(xs).std(0)+1.,abs(av)*.2+1.]
    (u,c),w,mu,sd=prep(gx,dict(mu=mu,sd=sd,models={"outcome":mod.state_dict()}))
    for asset in (av,mu[-len(av):]):
        with torch.no_grad():
            ff=torch.tensor((np.column_stack((features(xs),np.tile(asset,(len(xs),1))))-mu)/sd,
                            dtype=torch.float32)
            b,a=mod(ff)
            m=score(gx,pack(xs),b>=0,a).numpy()
        for x,t in zip(xs,m,strict=True):
            q=Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,asset))
            assert validate(gx,x,q)
            np.testing.assert_allclose(physical(gx,q),t,rtol=0.,atol=.07)
    assert len(teaching(gx,xs[0],proposals(),parameters(gx))[0])==nb

