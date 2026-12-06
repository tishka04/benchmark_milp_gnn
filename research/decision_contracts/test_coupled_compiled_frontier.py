import numpy as np
import torch

from .coupled_compiled_baseline import parameters, proposals, trace, replay
from .coupled_compiled_network import prep, infer
from .coupled_full_distill import Network, case, features, physical
from .coupled_grid import validate, widths
from .coupled_pilot import scenarios


def test_compiled_rule_validates_against_independent_physics():
    g=case()
    opts=proposals()
    pp=parameters(g)
    x=scenarios(2,8,1,np.random.SeedSequence(13),"compiled_check")[0]
    for i in range(len(opts)):
        m,p=replay(g,x,opts,pp,i)
        assert validate(g,x,p)
        np.testing.assert_allclose(m,physical(g,p),rtol=0.,atol=2.e-8)
    stages=trace(g,x,opts,pp)
    assert np.all(np.diff([t for t,*_ in stages])>=0)
    assert np.all(np.diff([m[0,0] for _,m,*_ in stages])<=1.e-7)


def test_compiled_forward_recovers_original_decision():
    torch.set_num_threads(1)
    g=case()
    xs=scenarios(2,8,6,np.random.SeedSequence(82137),"compiled_nn_check")
    f=features(xs)
    mu,sd=f.mean(0),f.std(0).clip(.5)
    net=Network(f.shape[1],*widths(g,xs[0]))
    net.eval()
    ck=dict(mu=mu,sd=sd,models=dict(outcome=net.state_dict()))
    params=prep(g,ck)
    for x,t in zip(xs,f,strict=True):
        a=net.plan(g,x,torch.from_numpy((t-mu)/sd))
        b=infer(x,params)
        assert validate(g,x,b)
        assert np.array_equal(a.on,b.on)
        np.testing.assert_allclose(physical(g,a),physical(g,b),rtol=1.e-6,atol=.04)

