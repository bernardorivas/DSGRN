"""Check that the dense blowup traversal preserves PyCHomP's exact grades."""

from random import Random

import pychomp
import pytest

from DSGRN.Blowup.FlowGrading import _flow_grading


def compare(grid, adjacencies):
    reference, expected = pychomp.FlowGradedComplex(grid, adjacencies)
    dag, grading = _flow_grading(grid, adjacencies)
    assert isinstance(dag, pychomp.DirectedAcyclicGraph)
    assert isinstance(grading, pychomp.GradedComplex)
    assert dag.vertices() == reference.vertices()
    assert set(dag.edges()) == set(reference.edges())
    for cell in grid:
        assert grading.value(cell) == expected.value(cell)
    return grading


def test_neighbor_order_changes_grades():
    """Two unrelated sinks can be completed in either order."""
    grid = pychomp.CubicalComplex([2, 2])
    a, b, c, d = grid(2)
    rows = {a: [a], b: [], c: [], d: [b, c]}
    left = compare(grid, rows.__getitem__)
    rows[d].reverse()
    right = compare(grid, rows.__getitem__)
    assert left.value(b) != right.value(b)
    assert left.value(c) != right.value(c)


def test_pending_edges_and_nested_components():
    """The last root has pending edges into two different completed SCCs."""
    grid = pychomp.CubicalComplex([3, 3])
    a, b, c, d, e, f, g, h, i = grid(2)
    rows = {
        a: [], b: [b], c: [d, b], d: [c, b], e: [d, f],
        f: [g, c], g: [e, b], h: [f, i], i: [g, c, h],
    }
    compare(grid, rows.__getitem__)


def test_deep_chain():
    grid = pychomp.CubicalComplex([2048])
    first = grid.size() - grid.size(1)
    compare(grid, lambda x: [x - 1] if x > first else [])


@pytest.mark.parametrize("boxes", [[3], [9, 4], [3, 4, 5], [3, 2, 2, 2, 2, 2]])
def test_random_flows(boxes):
    grid = pychomp.CubicalComplex(boxes)
    cells = list(grid(grid.dimension()))
    rng = Random(392)
    for _ in range(4):
        rows = {x: rng.sample(cells, rng.randint(0, 3)) for x in cells}
        compare(grid, rows.__getitem__)


def test_non_top_target_does_not_wrap():
    grid = pychomp.CubicalComplex([3, 4])
    first = grid.size() - grid.size(2)
    with pytest.raises(ValueError, match="outside the top cells"):
        _flow_grading(grid, lambda x: [first - 1])
