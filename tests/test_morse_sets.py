"""Morse supports from existing transitions, without constructing Morse arrows."""

from types import SimpleNamespace

import pychomp
import pytest

from DSGRN import Blowup, Network, ParameterGraph


MIXED = "X : (X)(~Y)\nY : (X)(Y)"
RING = "X : ~Z\nY : ~X\nZ : ~Y"


@pytest.mark.parametrize("spec,index", [(MIXED, 47), (RING, 13)])
@pytest.mark.parametrize("prune", [True, False])
def test_morse_sets_match_vertices(spec, index, prune, monkeypatch):
    pg = ParameterGraph(Network(spec))
    mg, stg, grading = Blowup.ConleyMorseGraph(pg.parameter(index), prune_grad=prune)
    expected = {v: frozenset(x for x in stg.complex()(stg.dim) if grading.value(x) == v)
                for v in mg.vertices()}

    def unexpected(*args):
        pytest.fail("Sets alone should not require Morse graph reachability or reduction")

    monkeypatch.setattr(pychomp.DirectedAcyclicGraph, "descendants", unexpected)
    monkeypatch.setattr(pychomp.DirectedAcyclicGraph, "transitive_reduction", unexpected)
    supports = Blowup.ConleyMorseSetsFromSTG(stg, prune_grad=prune)
    assert supports == expected
    assert all(isinstance(cells, frozenset) for cells in supports.values())
    assert all(len(cells) == mg.vertex_label(v)[1] for v, cells in supports.items())
    if spec == MIXED:
        # This eight-cell Morse set has a zero Conley index and survives pruning.
        assert frozenset({203, 204, 205, 211, 213, 219, 220, 221}) in supports.values()


def test_gradient_prunes_a_transient_cell_with_a_self_loop():
    pg = ParameterGraph(Network("X : ~Y\nY : ~X"))
    stg = Blowup.CubicalBlowupGraph(pg.parameter(4))
    cell = next(iter(stg.complex()(stg.dim)))
    stg.digraph.add_edge(cell, cell)
    assert {cell} not in Blowup.ConleyMorseSetsFromSTG(stg).values()
    assert {cell} in Blowup.ConleyMorseSetsFromSTG(stg, prune_grad=False).values()


def test_transition_union_without_gradients():
    pg = ParameterGraph(Network(MIXED, edge_blowup="none"))
    left, right = [Blowup.CubicalBlowupGraph(pg.parameter(i)) for i in (26, 426)]
    union = SimpleNamespace(complex=left.complex, digraph=pychomp.DiGraph())
    for cell in left.digraph.vertices():
        union.digraph.add_vertex(cell)
        for target in left.digraph.adjacencies(cell) | right.digraph.adjacencies(cell):
            union.digraph.add_edge(cell, target)
    mg, grading = Blowup.ConleyMorseGraphFromSTG(union, prune_grad=False)
    supports = Blowup.ConleyMorseSetsFromSTG(union, prune_grad=False)
    assert supports.keys() == mg.vertices()
    assert supports[grading.value(202)] == frozenset({202, 203, 204})
