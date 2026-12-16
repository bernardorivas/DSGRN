"""Regression checks for the cubical blowup and Conley–Morse graph."""

from collections import defaultdict

import networkx as nx
import pychomp
import pytest

import DSGRN


TOGGLE = "X : ~Y\nY : ~X"
MIXED = "X : (X)(~Y)\nY : (X)(Y)"
RING = "X : ~Z\nY : ~X\nZ : ~Y"
CHORD = "X : (~Y)(~Z)\nY : ~X\nZ : ~Y"
DENSE = "X : (Y)(~Z) : E\nY : (Z)(~X) : E\nZ : (X)(~Y) : E"
LEAF = "X : ~X\nY : X"


def parameter(spec, index):
    return DSGRN.ParameterGraph(DSGRN.Network(spec)).parameter(index)


@pytest.mark.parametrize("spec,index", [(MIXED, 47), (LEAF, 3), (CHORD, 55)])
def test_wall_and_rook_fields(spec, index):
    """Read masks on the unpadded grid, including the dummy threshold at a leaf."""
    graph = DSGRN.Blowup.CubicalBlowupGraph(parameter(spec, index))
    net = DSGRN.Network(spec, edge_blowup="none")
    masks = DSGRN.ParameterGraph(net).parameter(index).labelling()
    shape = [1 + max(1, len(net.outputs(k))) for k in range(net.size())]
    assert graph.num_boxes == shape
    assert graph.labelling == masks
    ordinary = pychomp.CubicalComplex(shape)
    by_coords = {tuple(ordinary.coordinates(c)): mask
                 for c, mask in zip(ordinary(net.size()), masks)}

    grid = graph.cubical_complex
    for cell in grid:
        coords = grid.coordinates(cell)
        fields = []
        for top in grid.topstar(cell):
            corner = grid.coordinates(top)
            # All walls on the extra layer are absorbing.
            mask = by_coords.get(tuple(corner), -1)
            field = []
            for k in range(net.size()):
                left = -1 if mask & (1 << k) else 1
                right = 1 if mask & (1 << (net.size() + k)) else -1
                assert graph.wall_label(top, k, -1) == left
                assert graph.wall_label(top, k, 1) == right
                if grid.cell_shape(cell) & (1 << k):
                    expected = (left + right) // 2
                else:
                    expected = left if coords[k] == corner[k] else right
                assert graph.rook_field_component(cell, top, k) == expected
                field.append(expected)
            assert graph.rook_field(cell, top) == field
            if not grid.rightfringe(top):
                fields.append(field)
        directions = [set(component) for component in zip(*fields)]
        gradient = [k for k, signs in enumerate(directions) if signs in ({1}, {-1})]
        assert graph.gradient_directions(cell) == gradient
        assert graph.opaque_directions(cell) == [k for k, s in enumerate(directions) if s == {-1, 1}]
        assert graph.equilibrium_cell(cell) == (not grid.rightfringe(cell) and not gradient)


def test_rook_field_is_a_copy():
    graph = DSGRN.Blowup.CubicalBlowupGraph(parameter(TOGGLE, 4))
    top = next(iter(graph.cubical_complex(graph.dim)))
    field = graph.rook_field(top, top)
    original = field.copy()
    field[0] = 99
    assert graph.rook_field(top, top) == original
    assert graph.rook_field_component(top, top, 0) == original[0]


def reference_flow(graph, a, b):
    """Require agreement of all incident top cells, even for a single axis."""
    face, coface = sorted((a, b), key=graph.cubical_complex.cell_dim)
    votes = {graph.flow_direction_top_cell(face, coface, top)
             for top in graph.top_star(coface)}
    if len(votes) != 1:
        return 0
    return votes.pop() * (1 if a == face else -1)


def test_flow_in_both_directions_and_all_codimensions():
    graph = DSGRN.Blowup.CubicalBlowupGraph(parameter(CHORD, 55))
    for face in graph.cubical_complex:
        for coface in graph.star(face):
            if face != coface:
                expected = reference_flow(graph, face, coface)
                assert graph.flow_direction(face, coface) == expected
                assert graph.flow_direction(coface, face) == -expected


def reference_edges(graph):
    """Apply each rule explicitly, using cubical incidence to find neighbors."""
    grid = graph.complex()
    for u in grid(graph.dim):
        a = graph.blowup2cubical(u)
        assert graph.cubical2blowup(a) == u
        loop = graph.level == 0 or (graph.self_edges and graph.equilibrium_cell(a))
        if not grid.rightfringe(u) and loop:
            yield u, u
        for k in range(graph.dim):
            # PyCHomP uses twisted periodic boundary conditions.
            v, = set(grid.topstar(grid.right(u, k))) - {u}
            if grid.rightfringe(u) or grid.rightfringe(v):
                if grid.rightfringe(u):
                    yield u, v
                if grid.rightfringe(v):
                    yield v, u
                continue

            b = graph.blowup2cubical(v)
            rules = []
            if graph.level >= 1:
                rules.append(reference_flow(graph, a, b))
            if graph.level >= 2:
                rules.append(graph.decision_wall_direction(a, b))
            if graph.level >= 3 and not graph.legacy:
                rules.append(graph.condition_3_1_direction(a, b))
            if graph.legacy:
                # The original cascade uses only the first nonzero direction.
                direction = next((d for d in rules if d), 0)
                if graph.level >= 3 and not direction:
                    direction, unstable = graph.cyclic_extension_direction(a, b)
                    for target in unstable:
                        yield (u if direction == -1 else v), graph.cubical2blowup(target)
                rules = [direction]
            if -1 not in rules:
                yield u, v
            if 1 not in rules:
                yield v, u

        # In the current definition unstable cells are added unconditionally.
        if (graph.level >= 3 and not graph.legacy
                and not grid.rightfringe(u) and graph.semi_opaque_cell(a)):
            cycles = graph.cycle_decomposition(graph.active_regulation_map(a))
            for target in graph.unstable_cells(a, [cycle for cycle in cycles if len(cycle) > 1]):
                yield u, graph.cubical2blowup(target)


@pytest.mark.parametrize("level", range(5))
@pytest.mark.parametrize("legacy", [False, True])
def test_transition_rules(level, legacy):
    p = parameter(RING, 13)
    graph = DSGRN.Blowup.CubicalBlowupGraph(p, level=level, legacy=legacy)
    assert set(graph.digraph_edges()) == set(reference_edges(graph))
    if not legacy and level >= 2:
        strict = DSGRN.Blowup.CubicalBlowupGraph(p, level=level, strict_intersection=True)
        assert strict.adjacency_lists() == graph.adjacency_lists()


@pytest.mark.parametrize("spec,index", [
    (TOGGLE, 4), (MIXED, 27), (MIXED, 47), (RING, 13), (DENSE, 921),
])
@pytest.mark.parametrize("prune", [True, False])
def test_conley_morse_graph(spec, index, prune):
    """Compare every grade, Morse label and reduced arrow with a direct construction."""
    mg, stg, graded = DSGRN.Blowup.ConleyMorseGraph(parameter(spec, index), prune_grad=prune)
    assert stg.level == 3 and not stg.legacy
    transitions = nx.DiGraph()
    grid = stg.complex()
    transitions.add_nodes_from(grid(stg.dim))
    transitions.add_edges_from(reference_edges(stg))
    assert set(stg.digraph_edges()) == set(transitions.edges)

    # Top cells of a grade must form one SCC. Every face inherits the minimum
    # incident grade, which matters for its relative homology.
    grade = graded.value
    components = defaultdict(set)
    for cell in transitions:
        components[grade(cell)].add(cell)
    sccs = nx.strongly_connected_components(transitions)
    assert set(map(frozenset, components.values())) == set(map(frozenset, sccs))
    for cell in grid:
        assert grade(cell) == min(grade(t) for t in grid.topstar(cell))

    dag = nx.DiGraph()
    dag.add_nodes_from(components)
    dag.add_edges_from((grade(u), grade(v)) for u, v in transitions.edges if grade(u) != grade(v))
    ranks = pychomp.ConnectionMatrix(graded).count()
    fringe = grade(grid.size() - 1)
    keep = set()
    for g, cells in components.items():
        if g == fringe:
            continue
        if prune:
            directions = [set(stg.gradient_directions(stg.blowup2cubical(c))) for c in cells]
            recurrent = not set.intersection(*directions)
        else:
            recurrent = len(cells) > 1 or any(transitions.has_edge(c, c) for c in cells)
        if g in ranks or recurrent:
            keep.add(g)

    # Preserve paths through pruned grades, then remove redundant arrows.
    reachable = nx.transitive_closure_dag(dag).subgraph(keep)
    expected = nx.transitive_reduction(reachable)
    assert set(mg.vertices()) == keep
    assert set(mg.edges()) == set(expected.edges)
    layers = nx.topological_generations(expected.reverse())
    ordered = [g for layer in layers for g in sorted(layer)]
    for i, g in enumerate(ordered):
        index_vector = tuple(ranks.get(g, [0] * (stg.dim + 1)))
        assert mg.vertex_label(g) == [i, len(components[g]), index_vector]


@pytest.mark.parametrize("boxes", [[2, 3, 4], [4, 3, 2, 5], [3, 2, 4, 2, 3, 2]])
def test_materialized_grading(boxes):
    """Include the wrapped cofaces on asymmetric grids in up to six dimensions."""
    from DSGRN.Blowup.ComputeMorseGraph import _materialize_grading

    grid = pychomp.CubicalComplex(boxes)
    grading = pychomp.construct_grading(grid, lambda cell: (101 * cell + 7) % 31)
    original = pychomp.GradedComplex(grid, grading)
    table = _materialize_grading(original)
    assert table is not original
    for cell in grid:
        assert table.value(cell) == original.value(cell)


def test_grading_storage_limit(monkeypatch):
    from DSGRN.Blowup import ComputeMorseGraph

    grid = pychomp.CubicalComplex([4, 3, 2])
    original = pychomp.GradedComplex(grid, pychomp.construct_grading(grid, lambda cell: 0))
    monkeypatch.setattr(ComputeMorseGraph, "_MAX_GRADE_BYTES", 1)
    assert ComputeMorseGraph._materialize_grading(original) is original


def test_supplied_exit_masks():
    """Match the parameter API, including a self-activator and a repressor."""
    p = parameter(MIXED, 47)
    a, stg, _ = DSGRN.Blowup.ConleyMorseGraph(p)
    b, explicit, _ = DSGRN.Blowup.ConleyMorseGraph(labelling=p.labelling(), num_thresholds=[2, 2])
    assert explicit.adjacency_lists() == stg.adjacency_lists()
    assert set(a.edges()) == set(b.edges())
    assert a.vertices() == b.vertices()
    assert all(a.vertex_label(v) == b.vertex_label(v) for v in a.vertices())


@pytest.mark.parametrize("mode", ["none", "neg", "pos", "all"])
def test_self_edge_labels(mode):
    """The same logic and order codes must produce identical ordinary boxes."""
    spec = "X : (~X)(Y)\nY : (X)(Y)"
    pg = DSGRN.ParameterGraph(DSGRN.Network(spec, edge_blowup=mode))
    ordinary = DSGRN.ParameterGraph(DSGRN.Network(spec, edge_blowup="none"))
    for i in (0, 27, 47, 1307):
        graph = DSGRN.Blowup.CubicalBlowupGraph(pg.parameter(i))
        assert graph.labelling == ordinary.parameter(i).labelling()


@pytest.mark.parametrize("invalid", [1.5, "1"])
def test_wall_masks_require_integers(invalid):
    with pytest.raises(TypeError):
        DSGRN.Blowup.CubicalBlowupGraph(labelling=[invalid, 0], num_thresholds=[1])
