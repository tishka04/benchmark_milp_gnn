"""Equal-budget diagnostic: test whether evaluating bundles beats one greedy suffix."""
import numpy as np

from .benchmark_native_commit_prune import attempt, candidate_list, main
from .benchmark_native_decoder import SL


def rollout(q, f, edits, c, route, incoming):
    delta, accepted = 0., 0
    for k, a, b in edits:
        trial, flow = q.copy(), f.copy()
        ok, change = attempt(trial, flow, k, a, b, c.st, c.costs, route, incoming)
        if ok:
            q, f = trial, flow
            delta += change
            accepted += 1
    return q, f, delta, accepted


def suffix_fork(c, base, route, incoming):
    """Reuse a common prefix. Two competing bundles use at most 128 total calls."""
    edits = candidate_list(c, base[2], True)
    q, f, delta, count = rollout(base[2], base[4], edits[:64], c, route, incoming)
    remaining = edits[64:]
    # Keep one branch ordered by avoided fuel cost; let the other favor
    # a different set of moves, conserving scarce hourly curtailment.
    greedy = remaining[:32]
    used = set(greedy)
    alternate = sorted((x for x in remaining if x not in used),
                       key=lambda x: (x[2]-x[1], x[1]))[:32]
    variants = [rollout(q, f, branch, c, route, incoming)
                for branch in (greedy, alternate)]
    chosen = min(range(len(variants)), key=lambda i: (variants[i][2], i))
    q1, f1, d1, n1 = variants[chosen]
    assert np.array_equal(q1[SL], base[2][SL])
    return ((base[0]+delta+d1, base[1], q1, base[3], f1, base[5]),
            dict(accepted=count+n1, eligible=len(edits),
                 calls=min(64,len(edits))+len(greedy)+len(alternate),
                 branch=chosen, alternate_delta=variants[1][2]-variants[0][2]))


if __name__ == "__main__":
    main(additional={"suffix_fork128": suffix_fork})
