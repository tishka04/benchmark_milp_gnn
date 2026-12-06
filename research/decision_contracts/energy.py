"""One-period electrical MILP and exact recourse for fixed binary decisions."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass(frozen=True)
class Site:
    capacity: float
    unit_fixed: float
    link_fixed: float
    marginal: float = 0


@dataclass(frozen=True)
class Instance:
    demand: float
    emergency_price: float
    sites: tuple[Site, ...]

    def __post_init__(self):
        if not self.sites:
            raise ValueError("A system requires at least one site")
        vals = [self.demand, self.emergency_price]
        vals += [x for s in self.sites for x in (s.capacity, s.unit_fixed, s.link_fixed, s.marginal)]
        if any(not np.isfinite(x) or x < 0 for x in vals):
            raise ValueError("Use finite, nonnegative electrical data")

    @property
    def n_bits(self):
        return 2 * len(self.sites)


@dataclass(frozen=True)
class Dispatch:
    bits: tuple[int, ...]
    generation: tuple[float, ...]
    emergency: float
    cost: float


def dispatch(instance, bits):
    """Merit order solves the conditional LP exactly (only a demand balance)."""
    bits = tuple(bits)
    if len(bits) != instance.n_bits or any(b not in (0, 1) for b in bits):
        raise ValueError("Expected one pair of binary decisions per site")
    remaining = instance.demand
    generation = [0.0] * len(instance.sites)
    cost = sum(s.unit_fixed * bits[2*i] + s.link_fixed * bits[2*i+1]
               for i, s in enumerate(instance.sites))
    for i, s in sorted(enumerate(instance.sites), key=lambda x: (x[1].marginal, x[0])):
        if bits[2*i:2*i+2] == (1, 1) and s.marginal < instance.emergency_price:
            generation[i] = min(remaining, s.capacity)
            remaining -= generation[i]
            cost += generation[i] * s.marginal
    return Dispatch(bits, tuple(generation), remaining, cost + remaining * instance.emergency_price)


def enumerate_exact(instance):
    return min((dispatch(instance, b) for b in product((0, 1), repeat=instance.n_bits)),
               key=lambda d: (d.cost, d.bits))


def solve_milp(instance):
    """Independent exact reference model; never used to generate training contracts."""
    n = len(instance.sites)
    cost = [v for s in instance.sites for v in (s.unit_fixed, s.link_fixed)]
    cost += [s.marginal for s in instance.sites] + [instance.emergency_price]
    A = np.zeros((2*n+1, 3*n+1))
    A[0, 2*n:] = 1
    for i,s in enumerate(instance.sites):
        for j in (0, 1):
            A[1+2*i+j, 2*i+j] = -s.capacity
            A[1+2*i+j, 2*n+i] = 1
    res = milp(cost, integrality=[1]*(2*n)+[0]*(n+1),
               bounds=Bounds(0, [1]*(2*n)+[np.inf]*(n+1)),
               constraints=LinearConstraint(A, [instance.demand]+[-np.inf]*(2*n),
                                            [instance.demand]+[0]*(2*n)))
    if not res.success or res.x is None:
        raise RuntimeError(res.message)
    d = dispatch(instance, tuple(int(round(x)) for x in res.x[:2*n]))
    if not np.isclose(d.cost, res.fun):
        raise RuntimeError("Fixed-binary recourse disagrees with MILP objective")
    return d


def canonical():
    return Instance(2, 5, (Site(2, 3, 3),))

