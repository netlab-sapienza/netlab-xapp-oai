"""Frozen SafeSlice-style XGBoost regression and discrete projection (clean study)."""
import math
from struct import pack, unpack


def load_fraction(urllc, embb):
    if not all(math.isfinite(v) and v >= 0 for v in (urllc, embb)):
        raise ValueError('invalid arrival counters')
    return urllc / (urllc + embb) if urllc + embb else None


def tree_value(tree, values):
    node = 0
    while tree['left_children'][node] != -1:
        value = values[tree['split_indices'][node]]
        go_left = tree['default_left'][node] if value is None else value < f32(tree['split_conditions'][node])
        node = (tree['left_children'] if go_left else tree['right_children'])[node]
    return tree['split_conditions'][node]


def f32(value):
    return unpack('f', pack('f', value))[0]


def risk(bundle, demand, share, cost):
    values = [None if value is None else f32(value) for value in (demand, share, cost)]
    estimate = f32(bundle['base'])
    for tree in bundle['trees']:
        estimate = f32(estimate + f32(tree_value(tree, values)))
    return min(1., max(0., estimate))


def select(bundle, demand, proposal, cost):
    if proposal not in (20, 30, 35):
        raise ValueError('unknown proposal')
    risks = {s: risk(bundle, demand, s, cost) for s in (20, 30, 35)}
    feasible = [s for s, r in risks.items() if r <= .01]
    if feasible:
        selected = min(feasible, key=lambda s: (abs(s-proposal), s))
    else:
        selected = min(risks, key=lambda s: (risks[s], abs(s-proposal), s))
    return selected, dict(costs=risks, feasible=feasible, demand=demand, prior_cost=cost)
