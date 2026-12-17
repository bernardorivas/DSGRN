"""Approximate sampling in log volume on a union of disjoint open regions."""

from numbers import Integral
from time import monotonic

import numpy as np

from .LogSampler import _center, _check_seed, _number, _walk


_MAX_PROPOSALS = 20_000
_SECONDS = 8.0


def _compile(solver, regions, ids, margin):
    # A bit identifies each parameter. Failure of one comparison rules out every parameter needing it.
    masks = {}
    for j, parameter in enumerate(ids):
        rows = regions[parameter]
        if not isinstance(rows, list):
            raise ValueError("Expected a list of log inequalities for each parameter.")
        bit = 1 << j
        for row in rows:
            if not isinstance(row, dict) or any(
                not isinstance(k, str) or not isinstance(v, Integral) or isinstance(v, bool)
                for k, v in row.items()
            ):
                raise ValueError("Expected integer coefficients in each log inequality.")
            key = tuple(sorted(row.items()))
            masks[key] = masks.get(key, 0) | bit

    everyone = (1 << len(ids)) - 1
    common = [dict(row) for row, mask in masks.items() if mask == everyone]
    other = [dict(row) for row, mask in masks.items() if mask != everyone]
    exclusions = [mask for mask in masks.values() if mask != everyone]
    A, b, E, f = solver.matrices(common + other, margin)
    split = len(A) - len(other)
    hull = (A[:split], b[:split], E, f, solver.strict_mask(common))
    return hull, A[split:], b[split:], everyone, exclusions


def volume_draws(solver, regions: dict[int, list[dict[str, int]]], count: int,
                 seed: int, margin: float = 0.0) -> list[tuple[int, dict[str, float]]]:
    """Run hit-and-run on the common constraints and retain proposals inside the union. Draws can be correlated. Log volume is relative to the feasible affine space."""
    _check_seed(seed)
    margin = _number(margin, "log margin")
    if type(count) is not int or not 1 <= count <= _MAX_PROPOSALS:
        raise ValueError(f"Request between 1 and {_MAX_PROPOSALS} log-volume draws.")
    if not isinstance(regions, dict) or not regions or any(type(k) is not int or k < 0 for k in regions):
        raise ValueError("Provide one or more nonnegative integer parameter IDs.")
    ids = sorted(regions)
    if len(ids) == 1:
        parameter = ids[0]
        draws = solver.sample(regions[parameter], count, seed, mode="random", margin=margin)
        return [(parameter, point) for point in draws]

    deadline = monotonic() + _SECONDS
    hull, checks, limits, everyone, exclusions = _compile(solver, regions, ids, margin)
    center = _center(*hull)
    if center is None:
        return []
    point, active = center
    A, b, E, _, _ = hull
    chain = _walk(point, A, b, E, active, _MAX_PROPOSALS, seed)

    accepted = []
    attempted = 0
    while attempted < _MAX_PROPOSALS and monotonic() < deadline:
        batch = []
        size = min(64, _MAX_PROPOSALS - attempted, max(8, count - len(accepted)))
        while len(batch) < size and monotonic() < deadline:
            batch.append(next(chain))
        if not batch:
            break
        # Compare each distinct row only once per proposal, regardless of graph size.
        failed = np.einsum("ij,kj->ik", batch, checks) >= limits
        for proposal, failures in zip(batch, failed):
            attempted += 1
            possible = everyone
            for row in np.flatnonzero(failures):
                possible &= ~exclusions[row]
                if not possible:
                    break
            if not possible:
                continue
            if possible.bit_count() != 1:
                raise ValueError("Overlapping regions prevent a unique parameter assignment.")
            parameter = ids[possible.bit_length() - 1]
            witness = solver.witness(proposal, regions[parameter], margin)
            accepted.append((parameter, witness))
            if len(accepted) == count:
                return accepted

    raise ValueError(
        f"Accepted {len(accepted)} of {attempted} log-volume proposals before the sampling limit. "
        "The selected regions may be too rare. Try fewer samples, a smaller margin or a broader selection."
    )
