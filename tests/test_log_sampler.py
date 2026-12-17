"""Check log-space witnesses independently in the original positive coordinates."""

from math import exp, log, sqrt

import numpy as np
import pytest

from DSGRN.LogSampler import LogSampler


def rule(left, op, factor=1, right=None):
    return dict(left=left, op=op, factor=factor, right=right)


def test_margin_is_applied_only_to_native_rows_before_normalization():
    s = LogSampler(["x", "y"], [rule("x", ">", 0.5), rule("x", "=", 2, "y")], 0.1, 10)
    rows = [{"x": 2, "y": -3}]
    A, b, E, f = s.matrices(rows, margin=0.25)
    np.testing.assert_array_equal(A, [[1, 0], [0, 1], [-1, 0], [0, -1], [-1, 0], [2, -3]])
    np.testing.assert_allclose(b, [log(10)] * 4 + [log(2), -0.25])
    np.testing.assert_array_equal(E, [[1, -1]])
    np.testing.assert_allclose(f, [log(2)])
    np.testing.assert_array_equal(s.strict_mask(rows), [False] * 4 + [True, True])
    assert s.sample(rows, 1, 1, margin=0.25) == []


def test_representative_has_maximum_normalized_minimum_slack():
    sampler = LogSampler(["L", "T"], [], exp(-2), exp(2))
    point, = sampler.sample([{"L": 1, "T": -1}], 5, 12, margin=0.2)
    # At the optimum both outer box faces and the oblique face are equidistant.
    radius = (4 - 0.2) / (2 + sqrt(2))
    assert log(point["L"]) == pytest.approx(radius - 2)
    assert log(point["T"]) == pytest.approx(2 - radius)
    assert sampler.sample([{"L": 1, "T": -1}], 1, 4, margin=4) == []


def test_hit_and_run_reproducible_and_respects_fixed_and_linked_variables():
    s = LogSampler(["L", "T", "U", "g"], [
        rule("g", "=", 0.7), rule("T", "=", 2, "g"),
        rule("L", ">=", 0.1), rule("L", "<", 0.5, "T"), rule("U", "<=", 8),
    ], 0.01, 10)
    rows = [{"L": 1, "T": -1}, {"T": 1, "U": -1}]
    points = s.sample(rows, 40, 123, mode="random", margin=0.3)
    assert points == s.sample(rows, 40, 123, mode="random", margin=0.3)
    assert points != s.sample(rows, 40, 124, mode="random", margin=0.3)
    assert len({p["L"] for p in points}) == len({p["U"] for p in points}) == 40
    for p in points:
        assert p["g"] == 0.7
        assert p["T"] == pytest.approx(1.4)
        assert 0.1 <= p["L"] < 0.5 * p["T"]
        assert p["T"] * exp(0.3) < p["U"] <= 8


def test_random_uses_relative_interior_and_handles_singletons():
    tied = LogSampler(["x", "y"], [rule("x", "<=", 1, "y"), rule("y", "<=", 1, "x")], 0.1, 10)
    points = tied.sample([], 12, 7, mode="random")
    assert len(set(p["x"] for p in points)) == 12
    assert all(p["x"] == pytest.approx(p["y"]) for p in points)
    assert tied.sample([{"x": 1, "y": -1}], 3, 2, mode="random") == []
    fixed = LogSampler(["x", "y"], [rule("x", "=", 1), rule("y", "=", 2)], 1, 2)
    assert fixed.sample([], 3, 7, mode="random") == [{"x": 1, "y": 2}] * 3
    single = LogSampler(["a"], [], 0.5, 0.5)
    assert single.sample([{"a": 1}], 1, 7) == [{"a": 0.5}]


@pytest.mark.parametrize("constraints,rows", [
    ([rule("x", "=", 1), rule("x", "=", 2)], []),
    ([rule("x", "=", 1, "y"), rule("x", ">", 1, "y")], []),
    ([rule("x", "=", 2, "y"), rule("y", "=", 2, "x")], []),
    ([rule("x", "<", 1, "x")], []),
    ([rule("x", "=", 100)], []),
    ([], [{"x": 1}, {"x": -1}]),
    ([], [{}]),
])
def test_infeasible_comparisons_return_no_witness(constraints, rows):
    assert LogSampler(["x", "y"], constraints, 0.1, 10).sample(rows, 1, 5) == []


@pytest.mark.parametrize("margin", [0, 0.02])
def test_nearby_pair_respects_both_sets_of_other_inequalities(margin):
    sampler = LogSampler(["x", "y", "z"], [rule("z", "=", 2), rule("x", ">", 0.2)], 0.1, 10)
    a = [{"x": 2, "y": -2}, {"x": 1, "z": -1}]
    b = [{"x": -1, "y": 1}, {"y": 1, "z": -1}]
    left, right = sampler.pair(a, b, 0, margin=margin)
    assert -margin / 2 - 0.001 < log(left["x"] / left["y"]) < -margin / 2
    assert margin < log(right["x"] / right["y"]) < margin + 0.001
    for p in (left, right):
        assert p["z"] == 2 and 0.2 < p["x"]
        assert max(p["x"], p["y"]) < 2 * exp(-margin)
    if not margin:
        assert max(abs(log(left[k] / right[k])) for k in left) < 0.001


def test_pair_requires_one_reachable_wall():
    s = LogSampler(["x", "y"], [rule("x", "<=", 1)], 0.1, 10)
    assert s.pair([{"x": 1}], [{"x": -1}], 0) == []
    with pytest.raises(ValueError, match="single"):
        s.pair([{"x": 1}], [{"x": 1}], 0)
    with pytest.raises(ValueError, match="single"):
        s.pair([{"x": 1}, {"y": -1}], [{"x": -1}, {"y": 1}], 0)


def test_input_and_candidate_validation():
    with pytest.raises(ValueError):
        LogSampler(["x", "x"], [], 0.1, 2)
    for bounds in [(0, 1), (1, 0.1), (-1, 1), (0.1, float("inf"))]:
        with pytest.raises(ValueError):
            LogSampler(["x"], [], *bounds)
    for entry in [rule("x", "=", 0), rule("x", "=", float("nan")), rule("x", "!"), rule("y", "="), {}]:
        with pytest.raises(ValueError):
            LogSampler(["x"], [entry], 0.1, 2)
    s = LogSampler(["x"], [], 0.1, 2)
    for rows in [[{"x": True}], [{"other": 1}], [{"x": 0.2}], [None]]:
        with pytest.raises(ValueError):
            s.sample(rows, 1, 0)
    for args in [dict(margin=-1), dict(margin=float("nan")), dict(mode="invalid")]:
        with pytest.raises(ValueError):
            s.sample([], 1, 0, **args)
    with pytest.raises(ValueError):
        s.witness([0.0], [{"x": 1}])
    with pytest.raises(ValueError):
        s.witness([float("inf")], [])
    with pytest.raises(ValueError):
        s.witness([log(3)], [])


def test_constants_allow_omitted_right_and_candidates_cannot_override_fixed_values():
    s = LogSampler(["x"], [dict(left="x", op="=", factor=1)], 0.1, 2)
    assert s.sample([], 1, 8) == [{"x": 1}]
    with pytest.raises(ValueError):
        s.witness([log(1.1)], [])


def test_too_thin_for_a_float_witness_is_unresolved():
    s = LogSampler(["x"], [rule("x", ">", 1), rule("x", "<", np.nextafter(1.0, 2.0))], 0.5, 2)
    with pytest.raises(ValueError):
        s.sample([], 1, 1)
