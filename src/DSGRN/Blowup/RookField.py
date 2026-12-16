"""Bulk evaluation of the paper's rook rules on a padded cubical grid."""

from operator import index

import numpy as np


def _wall_extrema(graph):
    """Return the bitwise AND and OR of exits over each physical top star."""
    # Odd coordinates represent intervals, even coordinates their faces.
    # A face's top star is the union of the adjacent intervals' top stars.
    # Replicating the single incident interval at either boundary is exact.
    shape = tuple(reversed(graph.num_boxes))
    mask = (1 << (2 * graph.dim)) - 1
    labels = np.fromiter((index(graph.labelling[i]) & mask for i in range(graph.pv[-1])),
                         dtype=np.uint32, count=graph.pv[-1]).reshape(shape)

    def extend(values, combine):
        for axis in range(graph.dim):
            source = np.moveaxis(values, axis, 0)
            target = np.empty((2 * len(source) + 1,) + source.shape[1:], dtype=values.dtype)
            target[1::2] = source
            target[0] = source[0]
            target[-1] = source[-1]
            combine(source[:-1], source[1:], out=target[2:-1:2])
            values = np.moveaxis(target, 0, axis)
        return values

    return extend(labels, np.bitwise_and), extend(labels, np.bitwise_or)


def _first_rule(graph):
    """Compute allowed moves and unanimous nonzero rook directions for F1."""
    every, some = _wall_extrema(graph)
    shape = tuple(reversed(graph.blowup_grid_size))
    physical = (slice(None, -1),) * graph.dim
    # All moves out of fringe are allowed. Physical cells never enter fringe.
    moves = np.full(shape, (1 << (2 * graph.dim)) - 1, dtype=np.uint32)
    moves[physical] = 0
    gradient = np.zeros(shape, dtype=np.uint32)
    for n in range(graph.dim):
        axis = -1 - n
        left, right = 1 << n, 1 << (n + graph.dim)
        # The odd slice contains the cofaces of the two neighboring even slices.
        lo = np.moveaxis(every, axis, 0)[1::2]
        hi = np.moveaxis(some, axis, 0)[1::2]
        exits_left, exits_right = (hi & left) != 0, (hi & right) != 0
        enters_left, enters_right = (lo & left) == 0, (lo & right) == 0
        edges = np.moveaxis(moves[physical], axis, 0)
        edges[1::2][exits_left] |= left
        edges[1::2][exits_right] |= right
        edges[:-1:2][enters_left] |= right
        edges[2::2][enters_right] |= left
        # Tangent components need agreement at both walls. Normal components
        # need agreement on the facing walls of the incident intervals.
        grad = np.moveaxis(gradient[physical], axis, 0)
        grad[1::2][(~exits_left & ~enters_right) | (~enters_left & ~exits_right)] |= left
        positive = np.ones_like(grad[::2], dtype=bool)
        negative = positive.copy()
        positive[:-1] &= ~exits_left
        positive[1:] &= ~enters_right
        negative[:-1] &= ~enters_left
        negative[1:] &= ~exits_right
        grad[::2][positive | negative] |= left
    return moves, gradient


def _cubical_cells(graph, gradient):
    """Transpose between parity classes on the blowup and PyCHomP shape blocks."""
    cells = np.empty(gradient.shape, dtype=np.intp)
    grid = graph.cubical_complex
    width = grid.size(graph.dim)
    positions = np.arange(width).reshape(tuple(reversed(grid.boxes())))
    normal = np.empty(grid.size(), dtype=np.uint32)
    for start in range(0, grid.size(), width):
        shape = grid.cell_shape(start)
        subgrid = tuple(slice((shape >> n) & 1, None, 2) for n in reversed(range(graph.dim)))
        cells[subgrid] = positions + start
        normal[start:start + width] = graph.top_shape ^ shape
    return cells, normal


def _refine(graph, moves, gradient, cells, normal):
    """Restrict scalar decisions to ambiguous walls and possible cycles."""
    # A decision wall requires an interior coface with a gradient normal.
    # At a boundary coface the paper's back-wall test always fails.
    interior = (slice(1, -2),) * graph.dim
    candidates = np.zeros(moves.shape, dtype=bool)
    candidates[interior] = (gradient[interior] & normal[cells[interior]]) != 0
    lookup = memoryview(cells.ravel())
    flags = memoryview(moves.ravel())
    positions = np.flatnonzero(candidates)
    strides = graph.blowup_jump
    for n in range(graph.dim):
        left, right = 1 << n, 1 << (graph.dim + n)
        cofaces = positions[(positions // strides[n]) % 2 == 1]
        for step, out, back in ((-strides[n], left, right), (strides[n], right, left)):
            double = ((moves.flat[cofaces] & out) != 0) & ((moves.flat[cofaces + step] & back) != 0)
            for i in cofaces[double].tolist():
                j = i + step
                decision = graph.decision_wall_direction(lookup[i], lookup[j])
                if decision == -1:
                    flags[i] &= ~out
                elif decision == 1:
                    flags[j] &= ~back

    if graph.level < 3:
        return []
    # A nontrivial cycle needs at least two actively regulated normal
    # targets. Each target has both signs, hence cannot be a gradient.
    opaque = normal[cells[interior]] & ~gradient[interior]
    candidates[interior] = (opaque & (opaque - 1)) != 0
    unstable = []
    for i in np.flatnonzero(candidates).tolist():
        face = lookup[i]
        if not graph.semi_opaque_cell(face):
            continue
        cycles = [c for c in graph.cycle_decomposition(graph.active_regulation_map(face))
                  if len(c) > 1]
        if cycles:
            for cycle in cycles:
                for n in cycle:
                    flags[i] &= ~((1 << n) | (1 << (graph.dim + n)))
            unstable.append((face, cycles))
    return unstable


def _emit(graph, moves, loops):
    """Build the ordinary PyCHomP graph in the original edge insertion order."""
    size = moves.size
    offset = graph.complex().size() - size
    vertices = list(range(offset, offset + size))
    for x in vertices:
        graph.digraph.add_vertex(x)
    rows = graph.digraph.adjacency_lists
    steps = graph.blowup_jump[:-1]
    # PyCHomP wraps a right neighbor modulo the entire block, even when
    # crossing an axis boundary. Preserve Python set order for identical SCC IDs.
    bits = {delta: (1 << (n + graph.dim), 1 << n)
            for n, step in enumerate(steps) for delta in (step, step - size)}
    flags = memoryview(moves.ravel())
    for i, u in enumerate(vertices):
        if loops[i]:
            rows[u].add(u)
        right = {vertices[(i + step) % size] for step in steps}
        for v in right:
            forward, backward = bits[v - u]
            if flags[i] & forward:
                rows[u].add(v)
            if flags[v - offset] & backward:
                rows[v].add(u)


def _packed_map(graph):
    """Evaluate F1 through F4, keeping scalar refinements for ambiguous cells."""
    moves, gradient = _first_rule(graph)
    cells, normal = _cubical_cells(graph, gradient)
    # Gradient queries also occur during decision walls and Morse pruning.
    gradients = np.empty(cells.size, dtype=np.uint32)
    gradients[cells] = gradient
    graph._packed_gradients = gradients
    unstable = _refine(graph, moves, gradient, cells, normal) if graph.level > 1 else []
    loops = np.zeros(moves.shape, dtype=bool)
    if graph.self_edges:
        physical = (slice(None, -1),) * graph.dim
        loops[physical] = gradient[physical] == 0
    _emit(graph, moves, memoryview(loops.ravel()))
    # U is a union after all removals. Iterate in cubical order as in Rule 3.2.
    for face, cycles in sorted(unstable):
        cell = graph.cubical2blowup(face)
        for target in graph.unstable_cells(face, cycles):
            graph.digraph.add_edge(cell, graph.cubical2blowup(target))
