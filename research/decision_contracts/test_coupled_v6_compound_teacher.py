import torch

from .coupled_v6_compound_teacher import case, events, pack, score, teacher, widths


def test_teacher_retains_only_nondominated_targets():
    g = case()
    xs = tuple(events(11084, 5, "compound"))
    q = pack(xs)
    nb, nc = widths(g, xs[0])
    raw = torch.rand((len(xs), nc), generator=torch.Generator().manual_seed(1510))
    bits = torch.ones((len(xs), nb), dtype=torch.bool)
    base = score(g, q, bits, raw, True)
    target, gain = teacher(g, q, bits, raw, base, steps=6)
    improved = score(g, q, bits, target, True)
    assert (improved[:, 0] <= base[:, 0] + .003).all()
    assert (improved[:, 1:3] <= base[:, 1:3] + 2e-5).all()
    assert (gain > .02).any()
    torch.testing.assert_close(gain, base[:, 2] - improved[:, 2])

