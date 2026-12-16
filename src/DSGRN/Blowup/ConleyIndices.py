"""Conley ranks from same-grade blocks of a flow-graded cubical boundary.

Cancelling a pair of equal grade preserves the homology of each diagonal
block. In the final connection matrix the diagonal blocks are zero, so
count() gives these Betti numbers. We compute only those numbers over F2.
Inter-grade maps are still available via pychomp.ConnectionMatrix.
"""
from collections import defaultdict
from math import prod

import numpy as np


# Limit the number of Python cell IDs and the width of the XOR columns.
# A return value of None requests the standard PyCHomP reduction.
_MAX_CRITICAL = 1 << 18
_MAX_BLOCK = 4096
_MAX_PROJECTIONS = 1 << 16


def _separate_fringe(boxes, top):
    """Check the padding and bounds on the top-cell SCC numbers."""
    if min(boxes) < 2 or top.min() < 0 or top.max() >= top.size:
        return False
    interior = top.reshape(tuple(reversed(boxes)))[(slice(None, -1),) * len(boxes)]
    return (not np.any(interior == top[-1])
            and np.count_nonzero(top == top[-1]) == top.size - interior.size)


def _product_indices(grades, blocks, strides):
    """Solve single-box blocks when their retained faces form a product."""
    top = grades[-1]
    n = int(top.max()) + 1
    counts = np.bincount(top, minlength=n)
    pos = np.flatnonzero((counts[top] == 1) & (top != top[-1]))
    labels = top[pos]
    # Count by shape to avoid converting the entire int32 table to intp.
    for row in grades[:-1]:
        counts += np.bincount(row, minlength=n)

    size = np.ones(len(pos), dtype=np.int32)
    degree = np.zeros(len(pos), dtype=np.int8)
    acyclic = np.zeros(len(pos), dtype=bool)
    for axis, step in enumerate(strides):
        shape = (len(blocks) - 1) ^ (1 << axis)
        facets = grades[blocks[shape]]
        sides = (facets[pos] == labels).astype(np.int8)
        sides += facets[pos + step] == labels
        size *= 1 + sides
        # An interval with 0, 1 or 2 retained endpoints contributes H1,
        # zero homology or H0, respectively. Take their tensor product.
        degree += sides == 0
        acyclic |= sides == 1

    # A face assigned to this unique box must be contained in retained
    # facets along all its fixed axes, by monotonicity of the grading.
    # Equality of sizes proves every intersection is actually present.
    product = size == counts[labels]
    solved = np.zeros(n, dtype=bool)
    solved[labels[product]] = True
    indices = {}
    for i in np.flatnonzero(product & ~acyclic):
        ranks = [0] * (len(strides) + 1)
        ranks[degree[i]] = 1
        indices[int(labels[i])] = ranks
    return solved, indices


def _match(grades, blocks, solved, dim):
    """Pair free cells with equal-grade cofaces at the same origin."""
    # A positive value encodes the matched axis + 1 for a lower cell.
    # Higher partners project to zero. Solved grades and fringe are skipped.
    status = np.zeros(len(solved), dtype=np.int8)
    status[solved] = -1
    status[grades[-1, -1]] = -1
    mate = status[grades]
    for axis in range(dim):
        bit = 1 << axis
        for shape, i in blocks.items():
            if shape & bit:
                continue
            j = blocks[shape | bit]
            pair = (mate[i] == 0) & (mate[j] == 0) & (grades[i] == grades[j])
            mate[i, pair] = axis + 1
            mate[j, pair] = -1
    return mate


def _betti(grid, grade, cells, grades, mate):
    """Project critical boundaries, then eliminate their columns over F2."""
    # One bit per critical cell. Expand a matched lower face y into the
    # other same-grade facets of its matched coface, in postorder.
    projection = {x: 1 << i for i, x in enumerate(cells)}

    def faces(x):
        return [y for y in grid.boundary({x}) if grades[y] == grade and mate[y] >= 0]

    def project(y):
        # Right facets increase position. At fixed position, a cycle would
        # require an unmatched step along its least changed axis. Both
        # endpoints would have been free and paired when processing it.
        pending = [(y, None)]
        while pending:
            if len(pending) + len(projection) > _MAX_PROJECTIONS:
                return False
            cell, children = pending.pop()
            if cell in projection:
                continue
            if children is None:
                children = faces(grid.right(cell, mate[cell] - 1))
                children.remove(cell)
                pending.append((cell, children))
                pending.extend((z, None) for z in children if z not in projection)
            else:
                column = 0
                for z in children:
                    column ^= projection[z]
                projection[cell] = column
        return True

    counts = [0] * (grid.dimension() + 1)
    pivots = {}
    # Cells arrive in increasing dimension. Each new pivot of boundary_k
    # subtracts one from both the k and k-1 Betti numbers.
    for x in cells:
        dim = grid.cell_dim(x)
        counts[dim] += 1
        # Once the lower kernel is spanned, no further column can add a
        # pivot in it, since boundary squared is zero.
        if dim == 0 or counts[dim - 1] == 0:
            continue
        column = 0
        for y in faces(x):
            if y not in projection and not project(y):
                return None
            column ^= projection[y]
        while column:
            pivot = column.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = column
                counts[dim] -= 1
                counts[dim - 1] -= 1
                break
            column ^= pivots[pivot]
    return counts


def _cubical_indices(grid, grades):
    """Return nonzero rank vectors for a DSGRN flow grading, or None."""
    boxes = grid.boxes()
    if not _separate_fringe(boxes, grades[-1]):
        return None
    # Every geometric fringe cell has only fringe top cofaces. If its
    # grade is not maximal, check that no other face inherits it as well.
    # On an axis of size b, the nonfringe grid has b vertices and b-1 intervals.
    fringe = grades[-1, -1]
    if grades[-1].max() != fringe:
        interior_size = prod(2 * b - 1 for b in boxes)
        if np.count_nonzero(grades == fringe) != grades.size - interior_size:
            return None
    blocks = {grid.cell_shape(i * grades.shape[1]): i for i in range(len(grades))}
    strides = np.cumprod([1] + boxes[:-1])
    solved, indices = _product_indices(grades, blocks, strides)
    mate = _match(grades, blocks, solved, grid.dimension())
    if mate.size - np.count_nonzero(mate) > _MAX_CRITICAL:
        return None
    groups = defaultdict(list)
    values = memoryview(grades.ravel())
    for cell in np.flatnonzero(mate == 0).tolist():
        groups[values[cell]].append(cell)
    partners = memoryview(mate.ravel())
    for label, cells in groups.items():
        if len(cells) > _MAX_BLOCK:
            return None
        ranks = _betti(grid, label, cells, values, partners)
        if ranks is None:
            return None
        if any(ranks):
            indices[label] = ranks
    return indices
