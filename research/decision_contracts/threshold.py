"""Hard threshold networks; project weights without differentiating a decision."""
from dataclasses import dataclass
from itertools import combinations, islice

import numpy as np
from scipy.optimize import linprog, minimize


def augment(x):
    return np.r_[np.asarray(x, dtype=float), 1.0]


def binary(score):
    return tuple(int(k) for k in (score >= 0))


@dataclass(frozen=True)
class Network:
    first: np.ndarray
    second: np.ndarray

    def trace(self, x):
        h = binary(self.first @ augment(x))
        return h, binary(self.second @ augment(h))


@dataclass(frozen=True)
class Obligation:
    x: np.ndarray
    hidden: tuple[int, ...]
    output: tuple[int, ...]


def project_row(w, inputs, targets, margin, tol=1e-8):
    """Project onto simultaneous halfspaces. None denotes certified infeasibility."""
    A = np.stack([augment(x) * (2*t-1) for x,t in zip(inputs,targets,strict=True)])
    if np.min(A @ w) >= margin:
        return w.copy()
    if len(A) == 1:
        row = A[0]
        return w + max(0, margin - row @ w) * row / (row @ row)
    rhs = np.full(len(A), margin)
    feasible = linprog(np.zeros(len(w)), A_ub=-A, b_ub=-rhs, bounds=(None, None),
                       method="highs")
    if feasible.status == 2:
        return None
    if not feasible.success:
        raise RuntimeError(f"Feasibility not established: {feasible.message}")
    res = minimize(lambda v: 0.5 * (v-w) @ (v-w), feasible.x,
                   jac=lambda v: v-w, method="SLSQP",
                   constraints=[{"type": "ineq", "fun": lambda v: A@v-rhs,
                                 "jac": lambda v: A}],
                   options={"ftol": 1e-11, "maxiter": 150})
    if not res.success or np.min(A @ res.x - rhs) < -tol:
        raise RuntimeError(f"Projection not established: {res.message}")
    return res.x


def realize(network, obligations, margin=0.1):
    """For a fixed trace per example, parameter blocks separate by neuron."""
    obs = tuple(obligations)
    if not obs or margin <= 0:
        raise ValueError("Nonempty obligations and positive margin required")
    layers = []
    for layer, x_attr, y_attr in [(network.first, "x", "hidden"),
                                  (network.second, "hidden", "output")]:
        X = [getattr(o, x_attr) for o in obs]
        rows = []
        for j,w in enumerate(layer):
            row = project_row(w, X, [getattr(o,y_attr)[j] for o in obs], margin)
            if row is None:
                return None
            rows.append(row)
        layers.append(np.asarray(rows))
    proposed = Network(*layers)
    if any(proposed.trace(o.x) != (o.hidden,o.output) for o in obs):
        raise RuntimeError("Projected network did not realize its trace")
    cost = sum(float(np.sum((a-b)**2)) for a,b in zip(layers,(network.first,network.second)))/2
    return proposed,cost


def internal_plans(hidden, *, radius=1, limit=8):
    def generate():
        for k in range(min(radius,len(hidden))+1):
            for flipped in combinations(range(len(hidden)),k):
                target = list(hidden)
                for j in flipped:
                    target[j] ^= 1
                yield tuple(target)
    return islice(generate(), limit)

