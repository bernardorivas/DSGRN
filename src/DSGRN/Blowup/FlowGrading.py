"""Flow grading for the dense top-cell numbering of a cubical blowup."""

import pychomp


def _flow_grading(grid, adjacencies):
    """Return the SCC DAG and the minimum incident top-cell grading.

    Match the DFS order in PyCHomP's StronglyConnectedComponents. Besides
    recording the same SCC partition, we need its *numbering* for the
    minimum on incident top cells. Visit roots from the last cell down and
    push targets onto a LIFO stack in the supplied iteration order.
    """
    n = grid.size(grid.dimension())
    offset = grid.size() - n
    dag = pychomp.DirectedAcyclicGraph()
    # Top cells form the final contiguous block. Each entry is 0 before
    # discovery, a positive preorder number while active, then ~grade.
    state = [0] * n
    serial = 0
    grade = 0
    active = []
    # A pending edge carries its target index. ~v marks the postorder
    # visit after all pending edges from v have been handled.
    work = []
    low = [0]
    # Record edges to finished components as ~grade. When an SCC closes,
    # the stack suffix from the start of its root contains precisely its
    # outgoing grades. Replace that suffix by this SCC for its parent.
    outgoing = []
    starts = []

    for root in reversed(range(n)):
        if state[root]:
            continue
        work.append(root)
        while work:
            v = work.pop()
            if v >= 0:
                if state[v]:
                    # Another branch reached this pending target. If it
                    # is still active it belongs to the same component.
                    if state[v] < 0:
                        outgoing.append(state[v])
                    continue
                serial += 1
                state[v] = link = serial
                active.append(v)
                work.append(~v)
                starts.append(len(outgoing))
                for target in adjacencies(offset + v):
                    u = target - offset
                    if not 0 <= u < n:
                        raise ValueError("Transition target is outside the top cells of this grid.")
                    mark = state[u]
                    if not mark:
                        work.append(u)
                    elif mark < 0:
                        outgoing.append(mark)
                    elif mark < link:
                        link = mark
                low.append(link)
            else:
                v = ~v
                link = low.pop()
                start = starts.pop()
                if state[v] == link:
                    label = ~grade
                    while True:
                        u = active.pop()
                        state[u] = label
                        if u == v:
                            break
                    dag.add_vertex(grade)
                    for child in set(outgoing[start:]):
                        dag.add_edge(grade, ~child)
                    del outgoing[start:]
                    if work:
                        outgoing.append(label)
                    grade += 1
                if link < low[-1]:
                    low[-1] = link

    grading = pychomp.construct_grading(grid, lambda x: ~state[x - offset])
    return dag, pychomp.GradedComplex(grid, grading)
