### ComputeMorseGraph.py
### MIT LICENSE 2024 Marcio Gameiro

import DSGRN
import pychomp
import numpy as np

from .ConleyIndices import _cubical_indices
from .FlowGrading import _flow_grading
from .MorseGraph import _morse_graph_from_indices, _morse_sets_from_indices


# Cap the grade table and temporary top row. Larger grids retain PyCHomP's
# lazy grading. This bound excludes the separate matching and XOR workspace.
_MAX_GRADE_BYTES = 128 * 1024 * 1024


def _grade_table(graded_complex):
    """Tabulate the minimum incident top-cell grade in one pass over the grid."""
    grid = graded_complex.complex()
    dim = grid.dimension()
    width = grid.size(dim)
    # Include the temporary top row created by fromiter in the storage budget.
    if (grid.size() + width) * np.dtype(np.int32).itemsize > _MAX_GRADE_BYTES:
        return None

    # PyCHomP orders cells in blocks of constant shape by increasing dimension.
    # Grades are SCC numbers bounded by the number of top cells, hence int32
    # suffices under the storage limit above.
    shapes = [grid.cell_shape(i * width) for i in range(1 << dim)]
    blocks = {shape: i for i, shape in enumerate(shapes)}
    strides = np.cumprod([1] + grid.boxes())
    grades = np.empty((len(shapes), width), dtype=np.int32)
    grades[-1] = np.fromiter((graded_complex.value(x) for x in grid(dim)),
                             dtype=np.int32, count=width)

    # Extend each shape in a single missing direction. The two cofaces'
    # top stars cover this face's top star, so their minimum is its grade.
    # The left coface wraps modulo the whole block (twisted periodicity).
    for i in reversed(range(len(shapes) - 1)):
        shape = shapes[i]
        bit = (shape + 1) & ~shape  # lowest missing direction
        cofaces = grades[blocks[shape | bit]]
        step = strides[bit.bit_length() - 1]
        np.minimum(cofaces[step:], cofaces[:-step], out=grades[i, step:])
        np.minimum(cofaces[:step], cofaces[-step:], out=grades[i, :step])
    return grades


def _materialize_grading(graded_complex, grades=None):
    """Give PyCHomP constant-time access to a flow grading when it fits."""
    if grades is None:
        grades = _grade_table(graded_complex)
    if grades is None:
        return graded_complex
    return pychomp.GradedComplex(graded_complex.complex(), memoryview(grades.ravel()).__getitem__)


def _conley_indices(graded_complex):
    """Compute just the ranks used by the graph, retaining a full-matrix fallback."""
    if graded_complex.complex().dimension() >= 2:
        grades = _grade_table(graded_complex)
        if grades is not None:
            indices = _cubical_indices(graded_complex.complex(), grades)
            if indices is not None:
                return indices
            graded_complex = _materialize_grading(graded_complex, grades)
    return pychomp.ConnectionMatrix(graded_complex).count()


def ConleyMorseGraph(parameter=None, labelling=None, num_thresholds=None, prune_grad=True,
                     level=3, legacy=False):
    """Return the Conley–Morse DAG, transition graph and PyCHomP grading.

    Supply a DSGRN parameter, or pass the ordinary box exit masks as
    ``labelling`` together with ``num_thresholds``. In dimension d, bit n marks
    the lower exit and bit d+n the upper exit along axis n. Use the ordinary
    grid (edge_blowup='none') and one threshold for each node with no outputs.

    The graph needs only the rank vectors of the graded homology. To
    obtain the full connection maps, pass the returned graded complex
    to pychomp.ConnectionMatrix.
    """
    # Check if input arguments are valid
    if parameter is None and (labelling is None or num_thresholds is None):
        raise ValueError('Either parameter or labelling and num_thresholds must be provided.')
    if parameter and (labelling or num_thresholds):
        raise ValueError('Only parameter or labelling and num_thresholds should be provided.')
    # Compute the multivalued map (state transition graph)
    stg = DSGRN.Blowup.CubicalBlowupGraph(parameter=parameter, labelling=labelling,
                                        num_thresholds=num_thresholds, level=level, legacy=legacy)
    morse_graph, graded_complex = ConleyMorseGraphFromSTG(stg, prune_grad=prune_grad)
    return morse_graph, stg, graded_complex


def _flow_indices(stg):
    """Grade the supplied transitions once and compute their Conley ranks."""
    dag, grading = _flow_grading(stg.complex(), stg.digraph.adjacencies)
    return dag, grading, _conley_indices(grading)


def ConleyMorseGraphFromSTG(stg, prune_grad=True):
    """Return the Morse graph and flow grading for an existing blowup graph.

    The graph must have one vertex per top cell on its padded cubical grid.
    For a union of transitions on the same grid, pass prune_grad=False.
    A shared parameter face has no single labelling for the gradient test.
    """
    scc_dag, graded_complex, indices = _flow_indices(stg)
    morse_graph = _morse_graph_from_indices(stg, scc_dag, graded_complex, indices, prune_grad)
    return morse_graph, graded_complex


def ConleyMorseSetsFromSTG(stg, prune_grad=True):
    """Return a dictionary mapping each retained SCC grade to a frozenset of top cells.

    Keys are the vertex IDs of ConleyMorseGraphFromSTG for the same transitions.
    The cell IDs belong to the padded blowup grid. This skips computing the
    reachability order and reduced arrows between Morse sets.

    Pass prune_grad=False for a union of transitions on a common grid when
    there is no single wall labelling for the gradient test.
    """
    dag, grading, indices = _flow_indices(stg)
    sets = _morse_sets_from_indices(stg, dag, grading, indices, prune_grad)
    return {grade: frozenset(cells) for grade, cells in sets.items()}
