"""Coordinate projections of constrained DSGRN parameter regions."""

from math import exp, log

import numpy as np

from .LogSampler import LogSampler, solve_lp
from .ParameterGeometry import log_inequalities, parameter_names

__all__ = ["parameter_ranges"]


def parameter_ranges(pg, index, *, constraints=(), lower=0.01, upper=100.0, margin=0.0):
    """Return each coordinate's numerical (infimum, supremum) in the original units.

    Pure products yield linear constraints in natural log coordinates. Bounds, comparisons and margin follow sample_parameters. Endpoints may be excluded by strict inequalities, and different coordinates can attain their extrema at different points. An infeasible region raises ValueError. Sums raise NotImplementedError.
    """
    rows = log_inequalities(pg, index)
    names = parameter_names(pg)
    solver = LogSampler(names, list(constraints), lower, upper)
    # Relaxing the inequalities first can leave only boundary points.
    witness = solver.sample(rows, 1, seed=0, margin=margin)
    if not witness:
        raise ValueError("The constraints are infeasible for this parameter and log margin.")

    # Every point of the relaxed polytope is a limit of strict points along the segment from the witness.
    A, b, E, f = solver.matrices(rows, margin)
    lo, hi = log(solver.lower), log(solver.upper)

    def endpoint(direction, i):
        result = solve_lp(direction, A_ub=A, b_ub=b, A_eq=E, b_eq=f, bounds=(None, None))
        if not result.success:
            raise ValueError(f"Could not resolve the range of {names[i]}.")
        y = result.x[i]
        if y <= lo:
            return solver.lower
        if y >= hi:
            return solver.upper
        return exp(y)

    ranges = {}
    for i, direction in enumerate(np.eye(len(names))):
        low, high = endpoint(direction, i), endpoint(-direction, i)
        if low == high:
            low = high = witness[0][names[i]]
        ranges[names[i]] = (low, high)
    return ranges
