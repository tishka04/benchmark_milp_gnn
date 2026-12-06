import torch

from .coupled_v6_compound_dual import refine
from .coupled_v6_compound_local import case, events, pack, score
from .coupled_grid import widths


def test_dual_teacher_never_labels_cap_violators():
    torch.set_num_threads(1)
    g=case(); xs=tuple(events(11823,8,"compound"))
    nb,nc=widths(g,xs[0]); q=pack(xs)
    rng=torch.Generator().manual_seed(969)
    a=.2+.6*torch.rand((len(xs),nc),generator=rng)
    b=a+.12*torch.randn(a.shape,generator=rng)
    bit=torch.ones((len(a),nb),dtype=torch.bool)
    cap=torch.minimum(score(g,q,bit,a,True),score(g,q,bit,b,True))
    # Row zero cannot be accepted, even if a candidate lowers the other metrics.
    cap[0,2]=-1.
    target,ok=refine(g,q,bit,a,b,cap,steps=12)
    out=score(g,q,bit,target,True)
    assert not ok[0] and ok[1:].any()
    assert (out[ok,:3] <= cap[ok,:3]+torch.tensor([.0021,2.1e-5,2.1e-5])).all()
    assert (target-a).abs().max() <= .350001
    torch.testing.assert_close(target[~ok],a[~ok])

