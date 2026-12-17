"""Check named coordinates against the native parameter graph and sampler."""

import json
from math import log, prod
from pathlib import Path

import pytest

import DSGRN as D
from DSGRN.ParameterGeometry import (
    locate_parameter,
    log_inequalities,
    order_inequalities,
    parameter_names,
    production_comparisons,
)

MIXED = "X : (X)(~Y)\nY : (X)(Y)"
POINT_49 = {
    "L[X->X]": 1, "L[Y->X]": 1, "U[X->X]": 2, "U[Y->X]": 4,
    "T[X->X]": 3, "T[X->Y]": 6,
    "L[X->Y]": 1, "L[Y->Y]": 1, "U[X->Y]": 4, "U[Y->Y]": 2,
    "T[Y->X]": 3, "T[Y->Y]": 9,
}


def test_native_sample_json():
    pg = graph(MIXED)
    raw = D.ParameterSampler(pg.network()).sample(pg.parameter(49))
    assert locate_parameter(pg, raw) == 49
    assert locate_parameter(pg, json.loads(raw)) == 49


def graph(spec):
    return D.ParameterGraph(D.Network(spec, edge_blowup="none"))


def native_rows(parameter):
    """Read the monomial comparisons directly from native DSGRN output."""
    rows = []
    for chain in json.loads(parameter.inequalities())["inequalities"].split(" && "):
        terms = chain.split(" < ")
        for left, right in zip(terms, terms[1:]):
            if left != "0":
                rows.append({**dict.fromkeys(left.split(), 1), **dict.fromkeys(right.split(), -1)})
    return rows


def check_product(pg, i, x):
    assert locate_parameter(pg, x) == i
    rows = log_inequalities(pg, i)
    assert all(sum(c * log(x[k]) for k, c in row.items()) < 0 for row in rows)
    assert sorted(map(sorted_items, rows)) == sorted(map(sorted_items, native_rows(pg.parameter(i))))


def sorted_items(row):
    return sorted(row.items())


def test_mixed_49_and_coincident_productions():
    pg = graph(MIXED)
    assert parameter_names(pg) == list(POINT_49)
    check_product(pg, 49, POINT_49)
    # Both mixed input combinations of each node now produce 2.
    x = {k: 1 if k.startswith("L") else 2 for k in POINT_49}
    x.update({"T[X->X]": 1.5, "T[X->Y]": 3, "T[Y->X]": 1.5, "T[Y->Y]": 3})
    check_product(pg, 210, x)


def test_native_sample_round_trips_for_every_mixed_2_region():
    pg = graph(MIXED)
    sampler = D.ParameterSampler(pg.network())
    for i in range(pg.size()):
        x = json.loads(sampler.sample(pg.parameter(i)))["Parameter"]
        assert locate_parameter(pg, x) == i


def test_essential_emt_and_threshold_swap():
    spec = Path(__file__).resolve().parents[1] / "networks" / "6D_2016_02_22_EMT_essential.txt"
    pg = graph(spec.read_text())
    sampler = D.ParameterSampler(pg.network())
    for i in (0, 5_390_784, 15_072_271):
        x = json.loads(sampler.sample(pg.parameter(i)))["Parameter"]
        check_product(pg, i, x)


def test_mixed_sum_product_uses_canonical_input_bits_and_sorted_threshold_indices():
    pg = graph("X : (Y + Z)(~A)\nY : X\nZ : X\nA : X")
    assert pg.network().inputs(0) == [3, 1, 2]
    x = {name: {"L": 1, "U": 3, "T": 2}[name[0]] for name in parameter_names(pg)}
    x.update({
        "U[A->X]": 4, "L[Y->X]": 2, "U[Y->X]": 5, "L[Z->X]": 3, "U[Z->X]": 10,
        "T[X->Y]": 40, "T[X->Z]": 7, "T[X->A]": 24,
    })
    i = locate_parameter(pg, x)
    assert i == 71_339
    p = pg.parameter(i)
    assert p.order()[0].permutation() == [1, 2, 0]
    assert p.logic()[0].hex() == "E79648"
    assert "T[X->Z], p1, p2, p4, p6, T[X->A], p3, T[X->Y]" in p.partialorders("T")
    comparisons = list(production_comparisons(pg, i))
    assert comparisons[1] == ([["U[A->X]"], ["L[Y->X]", "L[Z->X]"]], "T[X->Z]", "T[X->A]")
    values = []
    for factors, below, above in comparisons:
        value = prod(sum(x[name] for name in factor) for factor in factors)
        assert below is None or x[below] < value
        assert above is None or value < x[above]
        values.append(value)
    assert values[:8] == [5, 20, 8, 32, 12, 48, 15, 60]
    assert {"T[X->Z]": 1, "T[X->A]": -1} in order_inequalities(pg, i)
    with pytest.raises(NotImplementedError, match="sums"):
        log_inequalities(pg, i)


def test_basal_and_terminal_coordinates():
    pg = graph("A :\nB : ~A")
    x = {"B[A]": 3, "T[A->B]": 2, "L[A->B]": 1, "U[A->B]": 5, "T[B->]": 2}
    assert parameter_names(pg) == list(x)
    assert list(production_comparisons(pg, 3))[0] == ([["B[A]"]], "T[A->B]", None)
    check_product(pg, 3, x)


@pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan"), True, "1", None])
def test_invalid_coordinates(bad):
    with pytest.raises(ValueError, match="positive finite"):
        locate_parameter(graph(MIXED), {**POINT_49, "L[X->X]": bad})


def test_missing_or_extra_coordinates():
    pg = graph(MIXED)
    with pytest.raises(ValueError, match="Missing"):
        locate_parameter(pg, {})
    with pytest.raises(ValueError, match="Unknown"):
        locate_parameter(pg, {**POINT_49, "bogus": 1})
    with pytest.raises(ValueError, match="dictionary"):
        locate_parameter(pg, list(POINT_49))


@pytest.mark.parametrize("key,value", [
    ("T[X->X]", 2), ("T[X->X]", 2 + 1e-13), ("T[X->X]", 6), ("T[X->X]", 6 - 1e-13),
    ("U[X->X]", 1), ("U[X->X]", 0.5), ("U[X->X]", 1 + 1e-13),
])
def test_boundary_and_order_errors(key, value):
    with pytest.raises(ValueError, match="boundary|Boundary|tie"):
        locate_parameter(graph(MIXED), {**POINT_49, key: value})


def test_relative_separation_handles_small_and_large_scales():
    pg = graph(MIXED)
    x = dict(POINT_49)
    for key in ("L[X->X]", "U[X->X]", "T[X->X]", "T[X->Y]"):
        x[key] *= 1e-300
    check_product(pg, 49, x)
    # The X production can exceed the largest float while all coordinates remain finite.
    x.update({"L[X->X]": 1e300, "U[X->X]": 2e300, "L[Y->X]": 1e300, "U[Y->X]": 4e300})
    check_product(pg, 59, x)


def test_essential_exclusions_and_boolean_models():
    with pytest.raises(ValueError, match="essential"):
        locate_parameter(graph(MIXED + " : E"), POINT_49)
    for flag in ("B", "EB", "M"):
        pg = graph("A : A :" + flag)
        with pytest.raises(ValueError, match="Boolean"):
            locate_parameter(pg, {})
        with pytest.raises(ValueError, match="Boolean"):
            log_inequalities(pg, 0)


@pytest.mark.parametrize("index", [-1, 1600, 0.5, True])
def test_invalid_index(index):
    with pytest.raises(ValueError, match="index"):
        log_inequalities(graph(MIXED), index)
