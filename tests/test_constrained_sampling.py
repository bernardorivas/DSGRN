"""Public API checks for constrained DSGRN samples."""

from collections import Counter
from math import log

import pytest

import DSGRN as D


def graph(spec):
    return D.ParameterGraph(D.Network(spec, edge_blowup="none"))


def test_screening_separates_excluded_nodes_from_verified_nodes():
    pg = graph("A : A")
    fixed = {"L[A->A]": 1, "T[A->A]": 2, "U[A->A]": 5}
    constraints = [{"left": name, "op": "=", "factor": value, "right": None} for name, value in fixed.items()]
    result = D.sample_parameters(pg, [0, 1, 2], mode="screen", constraints=constraints)
    assert result["compatible"] == [1]
    assert result["excluded"] == [0, 2]
    assert not result["unresolved"]
    assert not result["samples"]
    result = D.sample_parameters(pg, [0, 1, 2], constraints=constraints)
    assert result["samples"] == [{"id": 1, "values": fixed}]


def test_seeded_balanced_draws_preserve_fixed_ratios_and_margin():
    pg = graph("X : (X)(~Y)\nY : (X)(Y)")
    options = dict(
        mode="random", count=8, seed=123, margin=0.1,
        constraints=[{"left": "U[X->X]", "op": "=", "factor": 2, "right": "L[X->X]"}],
    )
    result = D.sample_parameters(pg, [49, 50], **options)
    assert result == D.sample_parameters(pg, [49, 50], **options)
    assert result["method"] == "log"
    assert Counter(s["id"] for s in result["samples"]) == {49: 4, 50: 4}
    for sample in result["samples"]:
        point = sample["values"]
        assert point["U[X->X]"] == pytest.approx(2 * point["L[X->X]"])
        assert D.locate_parameter(pg, point) == sample["id"]
        for row in D.log_inequalities(pg, sample["id"]):
            assert sum(c * log(point[k]) for k, c in row.items()) < -0.1


def test_pair_crosses_the_requested_face():
    pg = graph("A : A")
    samples = D.sample_parameters(pg, [0, 1], mode="pair")["samples"]
    low, high = [s["values"] for s in samples]
    assert low["U[A->A]"] < low["T[A->A]"]
    assert high["U[A->A]"] > high["T[A->A]"]
    assert [D.locate_parameter(pg, point) for point in (low, high)] == [0, 1]
    with pytest.raises(ValueError, match="adjacent"):
        D.sample_parameters(pg, [0, 2], mode="pair")


def test_mixed_sum_product_numerical_witness():
    pg = graph("X : (Y + Z)(~A)\nY : X\nZ : X\nA : X")
    result = D.sample_parameters(pg, [71_339], seed=17, margin=0.01)
    assert result["method"] == "direct"
    assert result["compatible"] == [71_339]
    assert D.locate_parameter(pg, result["samples"][0]["values"]) == 71_339
