"""Continuous parameter regions in DSGRN's positive L, U, T and basal B coordinates."""

import json
from fractions import Fraction
from math import isfinite, prod
from numbers import Integral, Real

import DSGRN as D

__all__ = [
    "parameter_names",
    "locate_parameter",
    "order_inequalities",
    "production_comparisons",
    "log_inequalities",
]


class _Node:
    """The canonical factor order determines the bits of a production mask."""

    def __init__(self, network, d):
        self.name = network.name(d)
        if network.parameter_type(d) != "D":
            raise ValueError(
                f"{self.name} uses Boolean or multi-Boolean logic. "
                "Continuous geometry requires DSGRN logic at every node."
            )
        self.inputs = []
        self.factors = []
        for factor in network.logic(d):
            positions = []
            for source in factor:
                edge = f"[{network.name(source)}->{self.name}]"
                positions.append(len(self.inputs))
                self.inputs.append(("L" + edge, "U" + edge))
            self.factors.append(positions)
        self.thresholds = [
            f"T[{self.name}->{network.name(target)}]" for target in network.outputs(d)
        ] or [f"T[{self.name}->]"]
        self.basal = f"B[{self.name}]"

    def production(self, mask):
        if not self.inputs:
            return [[self.basal]]
        # Bit i selects the upper input level, even for a repressing edge.
        return [[self.inputs[i][(mask >> i) & 1] for i in factor] for factor in self.factors]

    def names(self):
        if not self.inputs:
            yield self.basal
        for k in (0, 1):
            for pair in self.inputs:
                yield pair[k]
        yield from self.thresholds


def _nodes(pg):
    network = pg.network()
    if prod(pg.logicsize(i) * pg.ordersize(i) for i in range(pg.dimension())) != pg.size():
        raise ValueError("Parameter count exceeds the native integer range.")
    return [_Node(network, d) for d in range(pg.dimension())]


def parameter_names(pg):
    """List coordinates in native node and input order, with thresholds in network output order.

    Zero-input nodes have a basal rate B[X]. A node without outputs has one threshold T[X->].
    """
    return [name for node in _nodes(pg) for name in node.names()]


def _coordinates(nodes, values):
    if not isinstance(values, dict) or not all(isinstance(name, str) for name in values):
        raise ValueError("Expected a dictionary of named parameter values.")
    result = {}
    for node in nodes:
        for name in node.names():
            if name not in values:
                raise ValueError(f"Missing parameter {name}.")
            x = values[name]
            if isinstance(x, bool) or not isinstance(x, Real):
                raise ValueError(f"{name} must be a positive finite number.")
            try:
                x = float(x)
            except OverflowError as exc:
                raise ValueError(f"{name} is outside the floating-point range.") from exc
            if not isfinite(x) or x <= 0:
                raise ValueError(f"{name} must be a positive finite number.")
            # Exact binary64 values avoid overflow and underflow in products of sums.
            result[name] = Fraction(x)
    unknown = values.keys() - result.keys()
    if unknown:
        raise ValueError(f"Unknown parameter {min(unknown)}.")
    return result


def _near(a, b):
    return abs(a - b) * 10**12 <= max(a, b)


def locate_parameter(pg, values):
    """Return the index containing a complete assignment of positive, finite values.

    Accept a named dictionary, the native ParameterSampler JSON string or its decoded Parameter wrapper. Comparisons within 1e-12 relative to the larger value are treated as boundary cases. Distinct productions may agree as long as they stay away from every threshold.
    """
    if isinstance(values, str):
        values = json.loads(values)
    if isinstance(values, dict) and isinstance(values.get("Parameter"), dict):
        values = values["Parameter"]
    nodes = _nodes(pg)
    x = _coordinates(nodes, values)
    logic, orders = [], []
    for node in nodes:
        for lower, upper in node.inputs:
            if x[lower] >= x[upper] or _near(x[lower], x[upper]):
                raise ValueError(f"Require {lower} < {upper} away from the boundary.")
        order = sorted(range(len(node.thresholds)), key=lambda j: x[node.thresholds[j]])
        thresholds = [node.thresholds[j] for j in order]
        for a, b in zip(thresholds, thresholds[1:]):
            if _near(x[a], x[b]):
                raise ValueError(f"Threshold tie or near tie between {a} and {b}.")
        n, m = len(node.inputs), len(thresholds)
        code = 0
        for mask in range(1 << n):
            value = prod(sum(x[name] for name in factor) for factor in node.production(mask))
            for j, threshold in enumerate(thresholds):
                if _near(value, x[threshold]):
                    raise ValueError(f"Boundary at {node.name}. Production p{mask} is at or near {threshold}.")
                if value > x[threshold]:
                    code |= 1 << (mask * m + j)
        width = ((1 << n) * m + 3) // 4
        logic.append(D.LogicParameter(n, m, f"{code:0{width}X}"))
        orders.append(D.OrderParameter(order))

    index = pg.index(D.Parameter(logic, orders, pg.network()))
    # The native index for an absent logic code is unsigned -1.
    if not 0 <= index < pg.size():
        raise ValueError("This assignment is excluded by the network's logic tables or essential flags.")
    return index


def _ordered_nodes(pg, index):
    if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < pg.size():
        raise ValueError(f"Expected a parameter index from 0 to {pg.size() - 1}.")
    nodes = _nodes(pg)
    parameter = pg.parameter(int(index))
    for node, logic, order in zip(nodes, parameter.logic(), parameter.order()):
        yield node, logic, [node.thresholds[j] for j in order.permutation()]


def order_inequalities(pg, index):
    """Return strict log-coordinate rows for L < U and consecutive threshold comparisons."""
    rows = []
    for node, _, thresholds in _ordered_nodes(pg, index):
        rows.extend({a: 1, b: -1} for a, b in node.inputs)
        rows.extend({a: 1, b: -1} for a, b in zip(thresholds, thresholds[1:]))
    return rows


def production_comparisons(pg, index):
    """Yield (factors, below, above) in native node and mask order.

    Each production is the product of the sums of its named factors. The two bounds are the nearest threshold names in increasing order, or None for an absent bound.
    """
    for node, logic, thresholds in _ordered_nodes(pg, index):
        for mask in range(1 << len(node.inputs)):
            j = logic.bin(mask)
            below = thresholds[j - 1] if j else None
            above = thresholds[j] if j < len(thresholds) else None
            yield node.production(mask), below, above


def log_inequalities(pg, index):
    """Return sparse rows satisfying sum(row[k] * log(value[k]) for k in row) < 0.

    For monomial productions these rows describe the entire open parameter region. Use production_comparisons for a network containing sums.
    """
    rows = order_inequalities(pg, index)
    for factors, below, above in production_comparisons(pg, index):
        if any(len(factor) != 1 for factor in factors):
            raise NotImplementedError("Log-linear inequalities require pure products without sums.")
        if below is not None:
            rows.append({below: 1, **{factor[0]: -1 for factor in factors}})
        if above is not None:
            rows.append({above: -1, **{factor[0]: 1 for factor in factors}})
    return rows
