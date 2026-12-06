"""Runnable proof-of-mechanism for the shared-cause electrical example."""
import json

import numpy as np

from .contracts import search
from .energy import canonical, dispatch, solve_milp
from .threshold import Network, Obligation, internal_plans, realize


def demo():
    instance = canonical()
    x = np.array([1.])
    network = Network(np.array([[0.,-.2]]), np.array([[2.,-1.],[2.,-1.]]))
    hidden, baseline_bits = network.trace(x)
    baseline = dispatch(instance, baseline_bits)
    contracts, evaluations = search(instance, baseline)
    choices = []
    for c in contracts:
        for h in internal_plans(hidden):
            result = realize(network, [Obligation(x,h,c.trial.bits)])
            if result is not None:
                candidate, cost = result
                choices.append((cost, -c.gain, h, candidate))
    cost, _, h, chosen = min(choices, key=lambda a: a[:3])
    actual = dispatch(instance, chosen.trace(x)[1])
    return {"before": baseline.cost, "after": actual.cost,
            "exact_optimum": solve_milp(instance).cost, "before_bits": baseline.bits,
            "after_bits": actual.bits, "hidden_before": hidden, "hidden_after": h,
            "parameter_cost": cost, "output_weights_unchanged":
            bool(np.array_equal(network.second, chosen.second)), "recourse_evaluations": evaluations}


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))

