import numpy as np
import torch

from .coupled_v6_compound_local import Head, NF, case, residual, local_inputs
from .coupled_coverage_benchmark import Plan, widths
from .coupled_grid import validate
from .coupled_compiled_baseline import parameters
from .coupled_reserve_decoder import score, deliver
from .coupled_v6_compound_teacher import events, pack


def test_local_and_dense_match_compiled_residual():
    rng=np.random.default_rng(1280)
    x=rng.normal(size=(2,8,NF)).astype(np.float32)
    torch.manual_seed(1180)
    counts=[]
    for shared in (True,False):
        m=Head(shared)
        assert not m(torch.from_numpy(x[None])).count_nonzero()
        torch.nn.init.normal_(m.net[-1].weight,std=.1)
        w=tuple(np.ascontiguousarray(q.detach().numpy(),np.float64) for q in m.parameters())
        p=m(torch.from_numpy(x[None]))[0]
        np.testing.assert_allclose(p.detach().numpy(),residual(x.astype(float),w,shared),atol=2e-6)
        counts.append(sum(q.numel() for q in m.parameters()))
    assert abs(counts[0]-counts[1]) <= 10


def test_physical_trajectory_trace_matches_decoder():
    g=case(); x=next(events(9232,1,"compound"))
    u,c=parameters(g); nb,nc=widths(g,x)
    rng=np.random.default_rng(816)
    b=rng.normal(size=nb); a=rng.uniform(-.3,1.3,nc)
    feat=local_inputs(x.demand,x.renewable,x.start_soc,u,c,b,a)
    assert feat.shape==(2,8,NF) and np.isfinite(feat).all()
    plan=Plan(*deliver(x.demand,x.renewable,x.start_soc,u,c,b,a,True))
    assert validate(g,x,plan)
    val,bk,rs,trace=score(g,pack([x]),torch.tensor(b[None]>=0),torch.tensor(a[None]),True,trace=True)
    np.testing.assert_allclose(trace["thermal"][0],plan.p,atol=2e-4)
    np.testing.assert_allclose(bk[0],plan.backup,atol=2e-4)
    np.testing.assert_allclose(rs[0],plan.reserve_shortfall,atol=2e-4)
    np.testing.assert_allclose(trace["flow"][0],plan.flow,atol=2e-4)
    np.testing.assert_allclose(trace["debt"][0,:,-1],0.,atol=2e-4)

