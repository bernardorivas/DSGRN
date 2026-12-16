"""Check packed rook transitions, exact iteration order and shared-face graphs."""

from math import prod
from random import Random
from types import SimpleNamespace

import pychomp
import pytest

import DSGRN


@pytest.mark.parametrize("thresholds", [[2, 2], [1, 2, 1], [1, 1, 2, 1]])
@pytest.mark.parametrize("level", [1, 2, 3, 4])
def test_packed_rules_against_scalar_intersection(thresholds, level):
    # Independent bits also exercise opposite walls with two exits.
    random = Random(901 + level)
    labels = [random.getrandbits(2 * len(thresholds)) for _ in range(prod(k+1 for k in thresholds))]
    options = dict(num_thresholds=thresholds, labelling=labels, level=level, self_edges=level % 2 == 1)
    fast = DSGRN.Blowup.CubicalBlowupGraph(**options)
    scalar = DSGRN.Blowup.CubicalBlowupGraph(**options, strict_intersection=True)
    assert fast._packed_gradients is not None
    assert scalar._packed_gradients is None
    assert fast.digraph.vertices() == scalar.digraph.vertices()
    for x in fast.digraph.vertices():
        # Order matters for the DFS, including at the twisted periodic boundary.
        assert list(fast.digraph.adjacencies(x)) == list(scalar.digraph.adjacencies(x))
    for cell in fast.cubical_complex:
        assert fast.gradient_directions(cell) == scalar.gradient_directions(cell)


@pytest.mark.parametrize("legacy", [False, True])
def test_regulation_targets(legacy):
    rng = Random(207)
    labels = [rng.randrange(64) for _ in range(27)]
    graph = DSGRN.Blowup.CubicalBlowupGraph(
        labelling=labels, num_thresholds=[2, 2, 2], legacy=legacy)
    for x in graph.cubical_complex:
        if graph.cubical_complex.rightfringe(x):
            continue
        coords = graph.cubical_complex.coordinates(x)
        normals = graph.inessential_directions(x)
        targets = range(3) if legacy else normals
        expected = {n: k for n in normals if 0 < coords[n] < graph.limits[n]
                    for k in targets if graph.active_regulation(x, n, k)}
        assert graph.active_regulation_map(x) == expected


def test_existing_stg_and_shared_face():
    network = DSGRN.Network("X : (X)(~Y)\nY : (X)(Y)", edge_blowup="none")
    pg = DSGRN.ParameterGraph(network)
    assert 426 in pg.adjacencies(26, "codim1")
    endpoints = []
    for i in (26, 426):
        mg, stg, grading = DSGRN.Blowup.ConleyMorseGraph(pg.parameter(i))
        again, grades = DSGRN.Blowup.ConleyMorseGraphFromSTG(stg)
        assert set(mg.edges()) == set(again.edges())
        assert {v: mg.vertex_label(v) for v in mg.vertices()} == {
            v: again.vertex_label(v) for v in again.vertices()}
        assert all(grading.value(x) == grades.value(x) for x in stg.complex())
        endpoints.append(stg)

    # A union has a common grid and outgoing rows, but no single set of wall labels.
    a, b = endpoints
    union = SimpleNamespace(complex=a.complex, digraph=pychomp.DiGraph())
    for x in a.digraph.vertices():
        union.digraph.add_vertex(x)
        for y in a.digraph.adjacencies(x) | b.digraph.adjacencies(x):
            union.digraph.add_edge(x, y)
    mg, grades = DSGRN.Blowup.ConleyMorseGraphFromSTG(union, prune_grad=False)
    dag, expected = pychomp.FlowGradedComplex(a.complex(), union.digraph.adjacencies)
    cm = pychomp.ConnectionMatrix(expected)
    ref = DSGRN.Blowup.MorseGraph(union, dag, expected, cm, prune_grad=False)
    assert all(grades.value(x) == expected.value(x) for x in a.complex())
    assert {v: mg.vertex_label(v) for v in mg.vertices()} == {
        v: ref.vertex_label(v) for v in ref.vertices()}
    assert set(mg.edges()) == set(ref.edges())
    assert grades.value(202) in mg.vertices()
    assert {x for x in union.digraph.vertices() if grades.value(x) == grades.value(202)} == {202, 203, 204}
