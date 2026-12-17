"""Coordinate projections in open and constrained log polytopes."""

from math import log

import pytest

import DSGRN as D


def graph(spec="A : A"):
    return D.ParameterGraph(D.Network(spec, edge_blowup="none"))


L, U, T = "L[A->A]", "U[A->A]", "T[A->A]"


def compare(left, op, factor, right=None):
    return {"left": left, "op": op, "factor": factor, "right": right}


def test_endpoints_are_limits_of_strict_feasible_points():
    # In region 1 the ordering is L < T < U. The margin requires T > 2 L and U > 2 T.
    result = D.parameter_ranges(graph(), 1, lower=0.5, upper=8, margin=log(2))
    assert list(result) == [L, U, T]
    assert result[L] == pytest.approx((0.5, 2))
    assert result[T] == pytest.approx((1, 4))
    assert result[U] == pytest.approx((2, 8))


def test_fixed_ratios_and_strict_comparisons():
    constraints = [compare(T, "=", 3), compare(U, "=", 4, T), compare(L, ">", 0.5), compare(L, "<=", 1)]
    result = D.parameter_ranges(graph(), 1, constraints=constraints)
    assert result[L] == pytest.approx((0.5, 1))
    assert result[T] == (3, 3)
    assert result[U] == pytest.approx((12, 12))


def test_weak_comparisons_can_force_a_single_point():
    constraints = [compare(L, "<=", 1), compare(L, ">=", 1), compare(T, "=", 2, L), compare(U, "=", 2, T)]
    result = D.parameter_ranges(graph(), 1, constraints=constraints)
    assert result[L] == pytest.approx((1, 1))
    assert result[T] == pytest.approx((2, 2))
    assert result[U] == pytest.approx((4, 4))


@pytest.mark.parametrize("constraints", [
    [compare(T, "=", 1, L)],
    [compare(L, ">", 1), compare(L, "<=", 1)],
    [compare(U, "<=", 0.001)],
    [compare(U, "=", 2), compare(U, "=", 3)],
])
def test_infeasible_even_if_closed_system_has_a_solution(constraints):
    with pytest.raises(ValueError, match="infeasible"):
        D.parameter_ranges(graph(), 1, constraints=constraints)


def test_margin_leaves_only_a_boundary_point():
    with pytest.raises(ValueError, match="infeasible"):
        D.parameter_ranges(graph(), 1, lower=1, upper=4, margin=log(2))


def test_mixed_2_products_bound_thresholds():
    pg = graph("X : (X)(~Y)\nY : (X)(Y)")
    fixed = {"L[X->X]": 1, "L[Y->X]": 1, "U[X->X]": 2, "U[Y->X]": 4}
    constraints = [compare(name, "=", value) for name, value in fixed.items()]
    result = D.parameter_ranges(pg, 49, constraints=constraints)
    assert result["T[X->X]"] == pytest.approx((2, 4))
    assert result["T[X->Y]"] == pytest.approx((4, 8))
    record = D.sample_parameters(pg, [49], constraints=constraints)["samples"][0]
    assert D.locate_parameter(pg, record["values"]) == 49
    assert all(result[k][0] <= x <= result[k][1] for k, x in record["values"].items())


def test_basal_coordinates_and_negative_logs():
    pg = graph("A :")
    result = D.parameter_ranges(pg, 0, constraints=[compare("B[A]", "=", 0.125)], lower=0.01, upper=0.5)
    assert result["B[A]"] == pytest.approx((0.125, 0.125))
    assert result["T[A->]"] == pytest.approx((0.125, 0.5))


def test_unsupported_or_invalid_models_and_constraints():
    with pytest.raises(NotImplementedError, match="sums"):
        D.parameter_ranges(graph("A : A + B\nB : A"), 0)
    with pytest.raises(ValueError, match="Boolean"):
        D.parameter_ranges(graph("A : A :B"), 0)
    with pytest.raises(ValueError, match="index"):
        D.parameter_ranges(graph(), 3)
    with pytest.raises(ValueError, match="variable"):
        D.parameter_ranges(graph(), 0, constraints=[compare("bogus", "<", 1)])
    with pytest.raises(ValueError, match="margin"):
        D.parameter_ranges(graph(), 0, margin=-1)
