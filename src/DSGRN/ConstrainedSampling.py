"""Draw and independently locate positive switching parameters in a selected set of DSGRN nodes."""

from collections import Counter
from math import isfinite
from numbers import Integral

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize

from .LogSampler import LogSampler
from .ParameterGeometry import (
    locate_parameter, log_inequalities, order_inequalities, parameter_names, production_comparisons,
)

__all__ = ["sample_parameters"]


def _search(pg, index, solver, names, margin, rng, count, random=False):
    """Numerical search for products of sums. Failure does not exclude a parameter."""
    rows = order_inequalities(pg, index)
    seed = int(rng.integers(2**32))
    first = solver.sample(rows, 1, seed, margin=margin)
    if not first:
        return []
    A, b, E, _ = solver.matrices(rows, margin)
    strict = solver.strict_mask(rows)
    x0 = np.log([first[0][name] for name in names])
    basis = null_space(E) if len(E) else np.eye(len(names))
    dimension = basis.shape[1]
    # Flatten the factors once so that each objective evaluation is vectorized.
    lookup = {name: i for i, name in enumerate(names)}
    variables, sums, products, comparisons = [], [], [], []
    for i, (factors, low, high) in enumerate(production_comparisons(pg, index)):
        products.append(len(sums))
        for factor in factors:
            sums.append(len(variables))
            variables.extend(lookup[name] for name in factor)
        if low is not None:
            comparisons.append((i, lookup[low], 1))
        if high is not None:
            comparisons.append((i, lookup[high], -1))
    prod, threshold, sign = np.array(comparisons).T

    def gap(x):
        terms = np.logaddexp.reduceat(x[variables], sums)
        rates = np.add.reduceat(terms, products)
        return sign * (rates[prod] - x[threshold]) - margin

    def verified(x):
        if np.min(gap(x)) <= 1e-11:
            return None
        try:
            point = solver.witness(x, rows, margin)
            actual = np.log([point[name] for name in names])
            if np.min(gap(actual)) > 1e-11 and locate_parameter(pg, point) == index:
                return point
        except ValueError:
            pass
        return None

    # Work inside the affine equality subspace, including fixed and shared values.
    # A slack variable lets us start outside the requested nonlinear region.
    def feasible(z):
        x = x0 + basis @ z[:-1]
        return np.concatenate((b - A @ x - strict * z[-1], gap(x) - z[-1]))

    points = []
    for attempt in range(max(4, 3 * count)):
        if dimension == 0:
            point = verified(x0)
            return [point] * count if point else []
        initial = rng.normal(size=dimension) if attempt or random else np.zeros(dimension)
        start = np.r_[initial, min(0.0, np.min(gap(x0 + basis @ initial)))]
        # Random linear perturbations explore different feasible directions.
        direction = rng.normal(size=dimension) if random else np.zeros(dimension)
        result = minimize(
            lambda z: -z[-1] - 0.08 * direction @ z[:-1] + 0.005 * (z[:-1] @ z[:-1]),
            start, method="SLSQP", constraints={"type": "ineq", "fun": feasible},
            options={"ftol": 1e-9, "maxiter": 120},
        )
        if np.isfinite(result.x).all():
            point = verified(x0 + basis @ result.x[:-1])
            if point is not None:
                points.append(point)
                if len(points) == count:
                    break
    return points


def sample_parameters(pg, ids, *, constraints=(), lower=0.01, upper=100.0, mode="representative",
                      count=1, seed=0, margin=0.0):
    """Screen or sample selected nodes under bounds and relative constraints.

    Each constraint has left, op, factor and optional right fields and means left op factor * right, with a missing right treated as 1. Margin is the minimum natural log ratio for strict DSGRN comparisons. For monomials, random mode balances verified nodes and volume mode targets uniform log volume on their union. Both use finite hit-and-run walks and draws can be correlated. For products containing sums, samples are numerical witnesses only. Counts refer to the requested total, except that a pair always gives two points. A failed nonlinear search is unresolved. Every reported witness maps back to its claimed index.
    """
    ids = list(ids)
    if not ids or any(not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < pg.size() for i in ids):
        raise ValueError("Choose valid parameter indices for this graph.")
    ids = list(dict.fromkeys(map(int, ids)))
    if mode not in ("representative", "screen", "random", "pair", "volume"):
        raise ValueError("Unknown sampling mode.")
    if type(count) is not int or count < 1 or type(seed) is not int or seed < 0 or not isfinite(margin) or margin < 0:
        raise ValueError("Use a positive count, a nonnegative integer seed and a nonnegative finite margin.")
    names = parameter_names(pg)
    net = pg.network()
    direct = any(len(term) > 1 for i in range(pg.dimension()) for term in net.logic(i))
    if mode == "volume" and direct:
        raise ValueError("Log-volume sampling requires pure products.")
    solver = LogSampler(names, list(constraints), lower, upper)
    rng = np.random.default_rng(seed)
    output = {"compatible": [], "excluded": [], "unresolved": [], "samples": [],
              "method": "direct" if direct else "log"}

    def sample_record(i, values):
        if locate_parameter(pg, values) != i:
            raise ValueError("A numerical sample failed its parameter ID check.")
        return {"id": i, "values": values}

    if mode == "pair":
        if direct:
            raise ValueError("Paired samples currently require pure products.")
        if len(ids) != 2 or ids[1] not in pg.adjacencies(ids[0], "codim1"):
            raise ValueError("Choose two adjacent parameters sharing a codimension-one face.")
        rows = [log_inequalities(pg, i) for i in ids]
        pair = solver.pair(*rows, seed, margin=margin)
        if not pair:
            raise ValueError("No verified crossing of this face was found within the supplied constraints.")
        output["samples"] = [sample_record(i, v) for i, v in zip(ids, pair, strict=True)]
        output["compatible"] = ids
        return output

    for i in ids:
        try:
            if direct:
                points = _search(pg, i, solver, names, margin, rng, 1)
            else:
                points = solver.sample(log_inequalities(pg, i), 1, seed, margin=margin)
            if not points:
                output["unresolved" if direct else "excluded"].append(i)
                continue
            record = sample_record(i, points[0])
        except ValueError:
            output["unresolved"].append(i)
            continue
        output["compatible"].append(i)
        if mode == "representative" and len(output["samples"]) < count:
            output["samples"].append(record)

    if mode == "volume":
        if output["unresolved"]:
            raise ValueError("Resolve uncertain nodes before sampling the union by log volume.")
        if output["compatible"]:
            from .LogVolume import volume_draws

            regions = {i: log_inequalities(pg, i) for i in output["compatible"]}
            points = volume_draws(solver, regions, count, seed, margin)
            output["samples"] = [sample_record(i, values) for i, values in points]
    if mode == "random" and output["compatible"]:
        # Equal allocation per ID, with a seeded random subset for any remainder.
        order = rng.permutation(output["compatible"]).tolist()
        allocation = Counter(order[i % len(order)] for i in range(count))
        for i, amount in allocation.items():
            if direct:
                points = _search(pg, i, solver, names, margin, rng, amount, random=True)
            else:
                points = solver.sample(log_inequalities(pg, i), amount, int(rng.integers(2**32)),
                                       mode="random", margin=margin)
            if len(points) < amount:
                raise ValueError(f"Could not verify the requested number of draws at parameter {i}. Try fewer draws.")
            output["samples"].extend(sample_record(i, p) for p in points)
    return output
