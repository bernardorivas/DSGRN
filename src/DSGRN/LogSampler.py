"""Linear sampling for positive monomials in natural log coordinates."""

from math import exp, fsum, gcd, isfinite, log
from numbers import Integral, Real
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog


def _number(value, label, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"Invalid {label}.")
    try:
        x = float(value)
    except OverflowError as exc:
        raise ValueError(f"Invalid {label}.") from exc
    if not isfinite(x) or x < 0 or (positive and x == 0):
        raise ValueError(f"Invalid {label}.")
    return x


def _check_seed(seed):
    if type(seed) is not int or seed < 0:
        raise ValueError("Use a nonnegative integer seed.")


def solve_lp(c, **kwargs):
    """Use serial HiGHS dual simplex without resetting a notebook's shared thread pool."""
    options = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
    with warnings.catch_warnings():
        # SciPy forwards the HiGHS thread option without recognizing it.
        warnings.filterwarnings("ignore", "Unrecognized options detected: .*(threads|parallel)", OptimizeWarning)
        result = linprog(c, **kwargs, method="highs-ds", options={**options, "threads": 1})
        if result.status == 4 and "HiGHS Status 0: Not Set" in result.message:
            # A previous call with another thread count can prevent HiGHS initialization.
            result = linprog(c, **kwargs, method="highs-ds", options={**options, "parallel": False})
    return result


def _center(A, b, E, f, strict):
    """Maximize the smallest Euclidean slack, excluding forced weak equalities."""
    n = A.shape[1]
    norms = np.linalg.norm(A, axis=1)
    active = norms > 0
    if np.any(~active & ((b < 0) | (strict & (b == 0)))):
        return None
    # Some closed half-spaces may force a lower-dimensional feasible set. When
    # the best radius is zero, any row with a positive optimal dual weight is
    # tight throughout that set. Keep its constraint and drop only its radius.
    inequalities = np.column_stack([A, norms])
    equalities = np.column_stack([E, np.zeros(len(E))])
    while True:
        sol = solve_lp(
            np.r_[np.zeros(n), -1.0], A_ub=inequalities, b_ub=b,
            A_eq=equalities, b_eq=f, bounds=[(None, None)] * n + [(None, 2048.0)],
        )
        if sol.status == 2:
            return None
        if not sol.success:
            raise ValueError("The log-space linear program did not resolve.")
        radius = sol.x[-1]
        if radius < -1e-10:
            return None
        if radius < 0:
            raise ValueError("The optimum is too close to zero to determine feasibility reliably.")
        if radius > 0:
            return sol.x[:-1], active
        forced = active & (sol.ineqlin.marginals < -1e-10)
        if not np.any(forced):
            raise ValueError("Could not identify the feasible affine space.")
        if np.any(forced & strict):
            # At a zero optimum, a nonzero dual objective suggests cancellation near a thin region.
            if fsum(np.r_[b * sol.ineqlin.marginals, f * sol.eqlin.marginals]) != 0:
                raise ValueError("The strict inequalities could not be resolved numerically.")
            return None
        active[forced] = False
        inequalities[forced, -1] = 0


def _walk(center, A, b, E, active, count, seed):
    """Seeded hit-and-run on the affine hull. Successive draws may be correlated."""
    equations = np.vstack([E, A[~active]])
    n = A.shape[1]
    if len(equations):
        # Avoid a square left singular-vector matrix when equations outnumber variables.
        _, singular, vectors = np.linalg.svd(equations, full_matrices=len(equations) < n)
        rank = np.count_nonzero(singular > np.finfo(float).eps * max(equations.shape) * singular[0])
        basis = vectors[rank:].T
    else:
        basis = np.eye(n)
    dim = basis.shape[1]
    if not dim:
        for _ in range(count):
            yield center
        return

    slopes = A[active] @ basis
    limits = b[active] - A[active] @ center
    offset = np.zeros(dim)
    rng = np.random.default_rng(seed)
    burn, spacing = max(32, 8 * dim), max(4, 2 * dim)
    for step in range(burn + count * spacing):
        direction = rng.normal(size=dim)
        rates = slopes @ direction
        remain = limits - slopes @ offset
        backward, forward = rates < -1e-13, rates > 1e-13
        if not backward.any() or not forward.any():
            raise ValueError("Could not bound a log-space sampling direction.")
        low = np.max(remain[backward] / rates[backward])
        high = np.min(remain[forward] / rates[forward])
        if not (isfinite(low) and isfinite(high) and low < high):
            raise ValueError("The feasible interval is too narrow to sample reliably.")
        offset += rng.uniform(low, high) * direction
        if step >= burn and (step + 1 - burn) % spacing == 0:
            yield center + basis @ offset


class LogSampler:
    """A positive box with optional multiplicative comparisons and fixed values."""

    def __init__(self, names: list[str], constraints: list[dict], lower: float, upper: float):
        if not isinstance(names, list) or not names or not all(isinstance(k, str) and k for k in names):
            raise ValueError("Provide nonempty variable names.")
        self.names = list(names)
        self._index = {name: i for i, name in enumerate(names)}
        n = len(names)
        if len(self._index) != n:
            raise ValueError("Duplicate variable name.")
        self.lower = _number(lower, "lower bound", positive=True)
        self.upper = _number(upper, "upper bound", positive=True)
        if self.lower > self.upper:
            raise ValueError("The lower bound exceeds the upper bound.")
        if not isinstance(constraints, list):
            raise ValueError("Expected a list of comparisons.")

        identity = np.eye(n)
        A = [*identity, *-identity]
        b = [log(self.upper)] * n + [-log(self.lower)] * n
        strict = [False] * (2 * n)
        E, f = [], []
        self._fixed = {}
        self._comparisons = []
        for item in constraints:
            if not isinstance(item, dict) or set(item) - {"right"} != {"left", "factor", "op"}:
                raise ValueError("Expected left, factor, op and an optional right variable in each comparison.")
            left, right, op = item["left"], item.get("right"), item["op"]
            if not isinstance(left, str) or left not in self._index or (
                right is not None and (not isinstance(right, str) or right not in self._index)
            ):
                raise ValueError("Unknown comparison variable.")
            if op not in ("=", "<=", ">=", "<", ">"):
                raise ValueError("Invalid comparison operator.")
            factor = _number(item["factor"], "comparison factor", positive=True)
            self._comparisons.append((self._index[left], op, factor, self._index.get(right)))
            row = identity[self._index[left]].copy()
            if right is not None:
                row[self._index[right]] -= 1
            if op == "=":
                E.append(row)
                f.append(log(factor))
                if right is None:
                    self._fixed[self._index[left]] = factor
            else:
                sign = -1 if op in (">", ">=") else 1
                A.append(sign * row)
                b.append(sign * log(factor))
                strict.append(op in ("<", ">"))
        self._A, self._b = np.array(A), np.array(b)
        self._E, self._f = np.array(E).reshape(-1, n), np.array(f)
        self._strict = np.array(strict, dtype=bool)

    def matrices(self, rows, margin=0.0):
        """Return A, b, E, f for Ay <= b, Ey = f. Native rows come last."""
        margin = _number(margin, "log margin")
        if not isinstance(rows, list):
            raise ValueError("Expected a list of log inequalities.")
        native = np.zeros((len(rows), len(self.names)))
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError("Expected sparse coefficient dictionaries.")
            for key, value in row.items():
                if key not in self._index or isinstance(value, bool) or not isinstance(value, Integral) or abs(int(value)) > 2**53:
                    raise ValueError("Invalid variable or integer coefficient in a log inequality.")
                native[i, self._index[key]] = value
        return np.vstack([self._A, native]), np.r_[self._b, np.full(len(rows), -margin)], self._E.copy(), self._f.copy()

    def strict_mask(self, rows):
        """Identify strict rows of A, including all DSGRN comparisons."""
        return np.r_[self._strict, np.ones(len(rows), dtype=bool)]

    def _verify(self, point, A, b, E, f, strict):
        point = np.asarray(point, dtype=float)
        if point.shape != (len(self.names),) or not np.isfinite(point).all():
            raise ValueError("Invalid log-space witness.")
        if (np.any(point > log(self.upper) + 1e-10) or np.any(point < log(self.lower) - 1e-10)
                or np.any(np.abs(E @ point - f) > 1e-10)):
            raise ValueError("The log-space witness violates bounds or equality constraints.")
        # Restore supplied constants exactly and guard exponentiation at box endpoints.
        vals = [self._fixed.get(i, min(self.upper, max(self.lower, exp(float(y)))))
                for i, y in enumerate(np.clip(point, log(self.lower), log(self.upper)))]
        for i, op, factor, j in self._comparisons:
            rhs = factor if j is None else factor * vals[j]
            if (op == "<" and vals[i] >= rhs) or (op == ">" and vals[i] <= rhs):
                raise ValueError("A strict comparison failed after exponentiation.")
            if op == "=" and j is None and vals[i] != rhs:
                raise ValueError("Conflicting fixed values could not be resolved numerically.")
        logs = np.log(vals)
        slack = b - A @ logs
        tol = 8 * np.finfo(float).eps * (1 + np.abs(b) + np.abs(A) @ np.abs(logs))
        if (np.any(slack[strict] <= tol[strict]) or np.any(slack < -tol) or
                np.any(np.abs(E @ logs - f) > 1e-10) or
                any(not self.lower <= x <= self.upper for x in vals)):
            raise ValueError("The numerical witness could not be verified. Check the bounds and margin.")
        return dict(zip(self.names, vals))

    def witness(self, log_point, rows, margin=0.0):
        """Convert a candidate to actual values and recheck its log-space constraints."""
        return self._verify(log_point, *self.matrices(rows, margin), self.strict_mask(rows))

    def sample(self, rows: list[dict[str, int]], count: int, seed: int, *,
               mode: str = "representative", margin: float = 0.0) -> list[dict[str, float]]:
        """Return one center or count hit-and-run samples, or [] for an infeasible system."""
        _check_seed(seed)
        if type(count) is not int or count < 1 or mode not in ("representative", "random"):
            raise ValueError("Choose representative or random mode and a positive sample count.")
        A, b, E, f = self.matrices(rows, margin)
        strict = self.strict_mask(rows)
        center = _center(A, b, E, f, strict)
        if center is None:
            return []
        point, active = center
        first = self._verify(point, A, b, E, f, strict)
        if mode == "representative":
            return [first]
        return [self._verify(y, A, b, E, f, strict) for y in _walk(point, A, b, E, active, count, seed)]

    def pair(self, rowsA: list[dict[str, int]], rowsB: list[dict[str, int]], seed: int, *,
             margin: float = 0.0) -> list[dict[str, float]]:
        """Approach a common reversed wall along two feasible line segments."""
        _check_seed(seed)
        matrices = [self.matrices(rows, margin) for rows in (rowsA, rowsB)]
        sides = []
        for A, *_ in matrices:
            group = {}
            for row in A[len(self._A):]:
                scale = gcd(*(int(v) for v in row))
                if not scale:
                    return []
                normal = tuple(row / scale)
                group[normal] = min(group.get(normal, scale), scale)
            sides.append(group)
        reversed_rows = [r for r in sides[0] if tuple(-v for v in r) in sides[1]]
        if len(reversed_rows) != 1:
            raise ValueError("Select regions sharing a single reversed log inequality.")
        wall = np.array(reversed_rows[0])
        scales = [sides[0].pop(tuple(wall)), sides[1].pop(tuple(-wall))]
        others = {}
        for group in sides:
            for row, scale in group.items():
                others[row] = min(others.get(row, scale), scale)
        common = [{k: int(x * scale) for k, x in zip(self.names, row) if x} for row, scale in others.items()]
        A, b, E, f = self.matrices(common, margin)
        strict = self.strict_mask(common)
        face = _center(A, b, np.vstack([E, wall]), np.r_[f, 0.0], strict)
        if face is None:
            return []
        anchor, _ = face
        pair = []
        for normal, scale in zip((wall, -wall), scales):
            required = float(margin) / scale
            side = _center(np.vstack([A, normal]), np.r_[b, -required], E, f, np.r_[strict, True])
            if side is None:
                return []
            direction = side[0] - anchor
            depth = -normal @ direction
            if depth <= required:
                raise ValueError("The shared wall could not be resolved numerically.")
            threshold = required / depth
            step = min((1 - threshold) / 2, 1e-4 / max(1.0, np.max(np.abs(direction))))
            y = anchor + (threshold + step) * direction
            pair.append(self._verify(y, np.vstack([A, normal]), np.r_[b, -required], E, f, np.r_[strict, True]))
        return pair
