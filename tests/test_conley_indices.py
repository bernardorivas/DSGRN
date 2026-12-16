"""Check cubical rank shortcuts against PyCHomP's full connection matrix."""

from random import Random

import pychomp
import pytest

from DSGRN.Blowup import ComputeMorseGraph, ConleyIndices


def graded_grid(boxes, interior, fringe=3):
    """Assign top grades once, then let PyCHomP extend them to faces."""
    grid = pychomp.CubicalComplex(boxes)
    top = {c: fringe if grid.rightfringe(c) else interior(tuple(grid.coordinates(c)))
           for c in grid(len(boxes))}
    return pychomp.GradedComplex(grid, pychomp.construct_grading(grid, top.__getitem__))


def cubical_counts(graded):
    grades = ComputeMorseGraph._grade_table(graded)
    return ConleyIndices._cubical_indices(graded.complex(), grades)


@pytest.mark.parametrize("dim", [1, 2, 3, 4])
def test_center_cube_and_surrounding_shell(dim):
    """The center has no retained facets. Its boundary hits the shell."""
    graded = graded_grid([4] * dim, lambda p: int(p == (1,) * dim))
    connection = pychomp.ConnectionMatrix(graded)
    shell = [1] + [0] * dim
    shell[dim - 1] += 1
    expected = {0: shell, 1: [0] * dim + [1]}
    assert cubical_counts(graded) == connection.count() == expected
    arrows = [(connection.value(x), connection.value(y))
              for x in connection.complex() for y in connection.complex().boundary({x})]
    assert arrows == [(1, 0)] * (2 if dim == 1 else 1)


def test_interval_with_one_retained_endpoint():
    """The final interval retains its right endpoint and contributes no ranks."""
    graded = graded_grid([4], lambda p: int(p[0] == 2))
    assert cubical_counts(graded) == pychomp.ConnectionMatrix(graded).count() == {0: [1, 0]}


def test_products_need_no_critical_cell_storage(monkeypatch):
    """Along the first axis, the four boxes retain 2, 0, 2, 1 endpoints."""
    graded = graded_grid([5, 2, 2], lambda p: (0, 3, 1, 2)[p[0]], fringe=4)
    monkeypatch.setattr(ConleyIndices, "_MAX_CRITICAL", 0)
    expected = {0: [1, 0, 0, 0], 1: [1, 0, 0, 0], 3: [0, 1, 0, 0]}
    assert cubical_counts(graded) == pychomp.ConnectionMatrix(graded).count() == expected


def test_non_product_single_box():
    """The central square retains all four edges but loses all four corners."""
    graded = graded_grid([4, 4], lambda p: 1 if p == (1, 1) else 2 if 1 in p else 0)
    expected = {0: [4, 0, 0], 1: [0, 3, 0]}
    assert cubical_counts(graded) == pychomp.ConnectionMatrix(graded).count() == expected


@pytest.mark.parametrize("boxes", [[5, 4], [3, 4, 5], [4, 3, 4, 3], [4, 2, 2, 2, 2, 2]])
def test_arbitrary_grade_blocks(boxes):
    rng = Random(71)
    for _ in range(3):
        graded = graded_grid(boxes, lambda p: rng.randrange(3))
        assert cubical_counts(graded) == pychomp.ConnectionMatrix(graded).count()


@pytest.mark.parametrize("fringe", [0, 1])
def test_fringe_cannot_share_an_interior_grade(fringe):
    graded = graded_grid([3, 3, 2], lambda p: int(p[0] == 0), fringe)
    assert cubical_counts(graded) is None
    assert ComputeMorseGraph._conley_indices(graded) == pychomp.ConnectionMatrix(graded).count()


def test_fringe_cannot_be_inherited_by_boundary_faces():
    """Top grades are distinct, but the physical boundary inherits the fringe grade."""
    graded = graded_grid([3, 3], lambda p: 2, fringe=1)
    assert cubical_counts(graded) is None


@pytest.mark.parametrize("width", [4, 5])
def test_interior_grade_can_exceed_fringe(width):
    """The outer shell separates the center of grade two from the fringe of grade one."""
    def interior(p):
        return 2 if 0 < p[0] < width - 2 and p[1:] == (1, 1) else 0

    graded = graded_grid([width, 4, 4], interior, fringe=1)
    expected = {0: [1, 0, 1, 0], 2: [0, 0, 0, 1]}
    assert cubical_counts(graded) == pychomp.ConnectionMatrix(graded).count() == expected


def test_fringe_must_be_uniform():
    grid = pychomp.CubicalComplex([3, 3, 2])

    def top(c):
        return 2 if c == grid.size() - 1 else int(grid.rightfringe(c))

    graded = pychomp.GradedComplex(grid, pychomp.construct_grading(grid, top))
    assert cubical_counts(graded) is None


@pytest.mark.parametrize("limit", ["_MAX_CRITICAL", "_MAX_BLOCK", "_MAX_PROJECTIONS"])
def test_reduction_limits_fall_back_to_full_matrix(monkeypatch, limit):
    rows = ((0, 2, 1), (1, 1, 2), (0, 2, 0))
    graded = graded_grid([4, 4, 2], lambda p: rows[p[1]][p[0]])
    expected = pychomp.ConnectionMatrix(graded).count()
    assert cubical_counts(graded) == expected
    monkeypatch.setattr(ConleyIndices, limit, 0)
    assert cubical_counts(graded) is None
    assert ComputeMorseGraph._conley_indices(graded) == expected
