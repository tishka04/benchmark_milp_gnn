"""Verified, discrete alternatives. Gains belong to a whole output assignment."""
from dataclasses import dataclass
from itertools import combinations

from .energy import Dispatch, dispatch


def conjunction(left, right):
    """Merge obligations by stable cause ID, or return None on contradiction."""
    merged = dict(left)
    for cause, target in right.items():
        if cause in merged and merged[cause] != target:
            return None
        merged[cause] = target
    return merged


@dataclass(frozen=True)
class Contract:
    trial: Dispatch
    changed: tuple[int, ...]
    gain: float

    @property
    def obligations(self):
        # Even unmodified outputs must be preserved: they are part of the certificate.
        return dict(enumerate(self.trial.bits))


def search(instance, baseline, *, max_evaluations=20, keep=5, min_gain=1e-8,
           individual_only=False):
    """Search structured pair moves and then remaining flips, with an explicit budget."""
    n = len(baseline.bits)
    singles = [(j,) for j in range(n)]
    pairs = [(j, j+1) for j in range(0,n,2)]
    structured = [p for p in pairs if baseline.bits[p[0]] == baseline.bits[p[1]]]
    other_pairs = [p for p in combinations(range(n), 2) if p not in structured]
    moves = singles if individual_only else structured + singles + other_pairs
    candidates = []
    evaluated = 0
    for move in moves[:max_evaluations]:
        b = list(baseline.bits)
        for j in move:
            b[j] ^= 1
        trial = dispatch(instance, b)
        evaluated += 1
        gain = baseline.cost - trial.cost
        if gain >= min_gain and gain > 0:
            candidates.append(Contract(trial, move, gain))
    candidates.sort(key=lambda c: (-c.gain, c.changed))
    return candidates[:keep], evaluated

