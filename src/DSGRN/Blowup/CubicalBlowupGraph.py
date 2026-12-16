### CubicalBlowupGraph.py
### MIT LICENSE 2024 Marcio Gameiro

# TODO: 1) The default value of self_edges is True (change it to False?)
#       2) Add 3D Morse sets plotting cpabilities

import DSGRN
import pychomp
import itertools
from operator import index as _index

from .RookField import _packed_map


# Tiny grids cost less to visit directly than to initialize the NumPy tables.
_MIN_PACKED_CELLS = 64


class CubicalBlowupGraph:
    """State transition graph on the top cells of the blowup complex.

    The multivalued maps F_0, ..., F_4 follow the definitions of the rook
    fields monograph (`Rook_Field_Paper_v2`), as aligned in the vendored
    DSGRN_utils of github.com/bernardorivas/RookFields. Passing `legacy=True`
    restores the earlier behavior of this file, which is needed to reproduce
    figures produced before the alignment; the differences are documented at
    each use of `self.legacy` below and measured in RookFields'
    `rookfields/reports/FINDINGS.md`.
    """

    def __init__(self, parameter=None, labelling=None, num_thresholds=None, self_edges=True,
                 level=3, legacy=False, strict_intersection=False):
        # Reproduce the superseded semantics of this file when requested
        self.legacy = legacy
        # Evaluate every condition of the intersection even where one provably
        # cannot fire, and assert that it does not. Slower; used by tests.
        self.strict_intersection = strict_intersection
        # Check if input arguments are valid
        if parameter is None and (labelling is None or num_thresholds is None):
            raise ValueError('Either parameter or labelling and num_thresholds must be provided.')
        if parameter and (labelling or num_thresholds):
            raise ValueError('Only parameter or labelling and num_thresholds should be provided.')
        # Extract info from parameter
        if parameter:
            # The blowup uses the ordinary box labels. Self-edge expansion
            # preserves the logic bits and threshold orders. Reusing them
            # avoids reconstructing two parameter graphs on each call.
            network = parameter.network()
            if network.pos_edge_blowup() or network.neg_edge_blowup():
                network = DSGRN.Network(network.specification(), edge_blowup='none')
                parameter = DSGRN.Parameter(parameter.logic(), parameter.order(), network)
            # Get parameter labelling
            labelling = parameter.labelling()
            # Number of thresholds (same as number of out edges, except that a node
            # with no out edges has one threshold, as in Parameter::labelling)
            num_thresholds = [max(len(network.outputs(n)), 1) for n in range(network.size())]
        # Parameter labelling
        self.labelling = labelling
        # Number of thresholds
        self.num_thresholds = num_thresholds
        # Space dimension
        self.dim = len(self.num_thresholds)
        # Add self edges if True (they are not necessary)
        self.self_edges = self_edges
        # Multivalued map level F_0, ..., F_4, used in every dimension (the default
        # is F_3; F_4 = F_3 under the paper's definitions)
        self.level = level
        # Max values for the indices of cells in the cubical complex X
        self.limits = [k + 1 for k in self.num_thresholds]
        # Number of boxes per dimension in the cubical complex X
        self.num_boxes = [k + 1 for k in self.num_thresholds]
        # A cubical complex in pychomp has open cells on the right boundary,
        # that is, the right most top cells do not contain the lower dimensional
        # faces on their right boundaries (actually their right boundaries are the
        # lower dimensional cells all the way on the left of the complex - the
        # cell complex has twisted periodic conditions). So to get a "full"
        # cubical complex as a subcomplex we pad with an extra layer of boxes.
        # The cells on the right most boundary are called fringe cells.
        # Define the cubical complex X (add one extra layer for fringe cells)
        self.cubical_complex = pychomp.CubicalComplex([k + 1 for k in self.num_boxes])
        # Blowup cubical complex Xb (double size plus one and add 1 for fringe cells)
        self.blowup_complex = pychomp.CubicalComplex([2 * (k + 1) for k in self.num_boxes])
        # Shape of top dimensional cells
        self.top_shape = 2**self.dim - 1
        # Grid size of the cubical complex X
        self.grid_size = self.cubical_complex.boxes()
        # Grid size of the blowup cubical complex Xb
        self.blowup_grid_size = self.blowup_complex.boxes()
        # Place values (or index offset in each dimension) for
        # actual cubical complex X (without the fringe layer)
        self.pv = [1]
        for k in self.num_boxes:
            self.pv.append(self.pv[-1] * k)
        # Index offset in each dimension for the cubical_complex
        self.jump = [1]
        for k in self.grid_size:
            self.jump.append(self.jump[-1] * k)
        # Index offset in each dimension for the blowup_complex
        self.blowup_jump = [1]
        for k in self.blowup_grid_size:
            self.blowup_jump.append(self.blowup_jump[-1] * k)
        # Memo tables for the cell-indexed quantities.  Every one of these is a
        # pure function of the cell and the (fixed) labelling, and each is
        # recomputed many times while the multivalued map is assembled.
        self._top_star_cache = {}
        self._star_cache = {}
        self._wall_mask_cache = {}
        self._rook_cache = {}
        self._gradient_cache = {}
        self._packed_gradients = None
        self._opaque_cache = {}
        self._equilibrium_cache = {}
        self._reg_map_cache = {}
        self._semi_opaque_cache = {}
        self._cover_labels_cache = {}
        # State Transition Graph (STG) on top cells (including fringe) of Xb
        self.digraph = pychomp.DiGraph()
        # # Add top cells of Xb (including fringe) as vertices
        # # Not necessary (verts are automatically added with edges)
        # for cell in self.blowup_complex(self.dim):
        #     self.digraph.add_vertex(cell)
        # Compute multivalued map (digraph)
        self.compute_multivalued_map()

    def complex(self):
        """Return the cell complex"""
        return self.blowup_complex

    def adjacencies(self):
        """Return a method to compute adjecencies"""
        return self.digraph.adjacencies

    def adjacency_lists(self):
        """Return the digraph adjacency lists"""
        return self.digraph.adjacency_lists

    def digraph_verts(self):
        """Return the digraph vertices"""
        return self.digraph.vertices()

    def digraph_edges(self):
        """Return the digraph edges"""
        return self.digraph.edges()

    def blowup2cubical(self, cell):
        """Return the cubical complex cell corresponding to a blowup complex cell"""
        # Get cell coordinates in the blowup complex
        cell_coords = self.blowup_complex.coordinates(cell)
        # Get cubical complex cell coordinates in the cubical complex
        cc_cell_coords = [k // 2 for k in cell_coords]
        # The odd coordinates give the directions of positive extent.
        cc_cell_shape = sum((k & 1) << n for n, k in enumerate(cell_coords))
        # Get the cubical complex cell index in the cubical complex
        cc_cell = self.cubical_complex.cell_index(cc_cell_coords, cc_cell_shape)
        return cc_cell

    def cubical2blowup(self, cc_cell):
        """Return the blowup complex cell corresponding to a cubical complex cell"""
        # Get cubical complex cell coordinates in the cubical complex
        cc_cell_coords = self.cubical_complex.coordinates(cc_cell)
        # Get the shape of the cubical complex cell
        cc_cell_shape = self.cubical_complex.cell_shape(cc_cell)
        # Get shape bit vector of the cubical complex cell
        cc_cell_shape_vec = [1 if cc_cell_shape & (1 << n) else 0 for n in range(self.dim)]
        # Get the cell coordinates in the blowup complex
        cell_coords = [2 * cc_cell_coords[n] + cc_cell_shape_vec[n] for n in range(self.dim)]
        # Get the cell index in the blowup complex
        cell = self.blowup_complex.cell_index(cell_coords, self.top_shape)
        return cell

    def essential_directions(self, cc_cell):
        """Return the essential (tangent) directions of a cubical cell"""
        shape = self.cubical_complex.cell_shape(cc_cell)
        return [n for n in range(self.dim) if (shape & (1 << n)) != 0]

    def inessential_directions(self, cc_cell):
        """Return the inessential (normal) directions of a cubical cell"""
        shape = self.cubical_complex.cell_shape(cc_cell)
        return [n for n in range(self.dim) if (shape & (1 << n)) == 0]

    def extension_directions(self, cc_face, cc_coface):
        """Return the extension directions of cc_face into cc_coface"""
        # face_inessential = self.inessential_directions(cc_face)
        # coface_essential = self.essential_directions(cc_coface)
        # # Directions essential for cc_coface and inessential for cc_face
        # ext_directions = set(coface_essential).intersection(face_inessential)
        face_shape = self.cubical_complex.cell_shape(cc_face)
        coface_shape = self.cubical_complex.cell_shape(cc_coface)
        # XOR shape (1 where cc_coface is 1 and cc_face is 0)
        xor_shape = coface_shape ^ face_shape
        # Directions essential for cc_coface and inessential for cc_face
        ext_directions = [n for n in range(self.dim) if xor_shape & (1 << n)]
        return ext_directions

    def star(self, cc_cell):
        """Return the list of cells in the star of cc_cell"""
        cached = self._star_cache.get(cc_cell)
        if cached is None:
            # Get the star of cc_cell (discard fringe cells)
            cached = [cell for cell in self.cubical_complex.star({cc_cell})
                      if not self.cubical_complex.rightfringe(cell)]
            self._star_cache[cc_cell] = cached
        return cached

    def top_star(self, cc_cell):
        """Return the list of cells in the top star of cc_cell"""
        cached = self._top_star_cache.get(cc_cell)
        if cached is None:
            # Get the top star of cc_cell (discard fringe cells)
            cached = [top_cell for top_cell in self.cubical_complex.topstar(cc_cell)
                      if not self.cubical_complex.rightfringe(top_cell)]
            self._top_star_cache[cc_cell] = cached
        return cached

    def adjacent_top_cells(self, cc_cell, n):
        """Return the list of (left, right) pairs of n-adjacent top cells of cc_cell"""
        # Get the top star of cc_cell
        cell_top_star = set(self.top_star(cc_cell))
        # Get list of (left, right) pairs of n-adjacent top cells
        adj_top_pairs = [(top_cell, top_cell + self.jump[n]) for top_cell in cell_top_star
                         if top_cell + self.jump[n] in cell_top_star]
        return adj_top_pairs

    def _wall_mask(self, cc_top_cell):
        """Return the packed exit bits for a top cell of the padded complex."""
        mask = self._wall_mask_cache.get(cc_top_cell)
        if mask is None:
            # Only ordinary boxes have entries in labelling. All walls of a
            # fringe box are absorbing, so every exit bit is set there.
            coords = self.cubical_complex.coordinates(cc_top_cell)
            if any(c == limit for c, limit in zip(coords, self.limits)):
                mask = (1 << (2 * self.dim)) - 1
            else:
                index = sum(c * stride for c, stride in zip(coords, self.pv))
                mask = _index(self.labelling[index])
            self._wall_mask_cache[cc_top_cell] = mask
        return mask

    def wall_label(self, cc_top_cell, n, side):
        """Return the label of the left (-1) or right (+1) n-wall."""
        bit = 1 << (n + (self.dim if side == 1 else 0))
        return side if self._wall_mask(cc_top_cell) & bit else -side

    def _rook_masks(self, cc_cell, cc_top_cell):
        """Bit sets of negative and positive rook components for an incident pair."""
        key = (cc_cell, cc_top_cell)
        cached = self._rook_cache.get(key)
        if cached is not None:
            return cached

        exits = self._wall_mask(cc_top_cell)
        left, right = exits & self.top_shape, exits >> self.dim
        tangent = self.cubical_complex.cell_shape(cc_cell)
        normal = self.top_shape ^ tangent
        coords = self.cubical_complex.coordinates(cc_cell)
        top = self.cubical_complex.coordinates(cc_top_cell)
        # In a normal direction the face is on exactly one wall. A left
        # exit or a right entrance gives -1; the other choices give +1.
        on_right = sum(1 << n for n in range(self.dim) if coords[n] != top[n])
        negative = normal & ((left & ~on_right) | (~right & on_right))
        positive = normal ^ negative
        # In a tangent direction, both wall signs must agree. If neither
        # or both walls are exits the component is zero (neither mask).
        negative |= tangent & left & ~right
        positive |= tangent & right & ~left
        self._rook_cache[key] = (negative, positive)
        return negative, positive

    def rook_field_component(self, cc_cell, cc_top_cell, n):
        """Return the n-th component of the rook field of cc_cell with respect to cc_top_cell"""
        negative, positive = self._rook_masks(cc_cell, cc_top_cell)
        bit = 1 << n
        return -1 if negative & bit else 1 if positive & bit else 0

    def rook_field(self, cc_cell, cc_top_cell):
        """Return the rook field of cc_cell with respect to cc_top_cell"""
        negative, positive = self._rook_masks(cc_cell, cc_top_cell)
        return [((positive >> n) & 1) - ((negative >> n) & 1) for n in range(self.dim)]

    def _direction_masks(self, cc_cell):
        """Intersect incident signs for every direction at once."""
        top_cells = self.top_star(cc_cell)
        if not top_cells:
            return 0, 0
        all_negative = all_positive = nonzero = self.top_shape
        for top in top_cells:
            negative, positive = self._rook_masks(cc_cell, top)
            all_negative &= negative
            all_positive &= positive
            nonzero &= negative | positive
        # Gradient means a constant nonzero sign. Opaque means both signs
        # occur and no incident component is zero.
        gradient = all_negative | all_positive
        return gradient, nonzero & ~gradient

    def gradient_directions(self, cc_cell):
        """Return the list of gradient directions of cc_cell"""
        cached = self._gradient_cache.get(cc_cell)
        if cached is None:
            if self._packed_gradients is None or self.cubical_complex.rightfringe(cc_cell):
                gradient, _ = self._direction_masks(cc_cell)
            else:
                gradient = int(self._packed_gradients[cc_cell])
            cached = [n for n in range(self.dim) if gradient & (1 << n)]
            self._gradient_cache[cc_cell] = cached
        return cached

    def opaque_directions(self, cc_cell):
        """Return the list of opaque directions of cc_cell"""
        cached = self._opaque_cache.get(cc_cell)
        if cached is None:
            _, opaque = self._direction_masks(cc_cell)
            cached = [n for n in range(self.dim) if opaque & (1 << n)]
            self._opaque_cache[cc_cell] = cached
        return cached

    def equilibrium_cell(self, cc_cell):
        """Return True if cc_cell is equilibrium cell and False otherwise"""
        cached = self._equilibrium_cache.get(cc_cell)
        if cached is not None:
            return cached
        cached = self._equilibrium_cell(cc_cell)
        self._equilibrium_cache[cc_cell] = cached
        return cached

    def _equilibrium_cell(self, cc_cell):
        return not self.cubical_complex.rightfringe(cc_cell) and not self.gradient_directions(cc_cell)

    def equilibrium_cells(self):
        """Return the list of equilibrium cells"""
        return [cc_cell for cc_cell in self.cubical_complex if self.equilibrium_cell(cc_cell)]

    def active_regulation(self, cc_cell, n, k):
        """Return True if the inessential direction n actively regulates the direction k"""
        # Get list of pairs of n-adjacent top cells
        adjacent_top_pairs = self.adjacent_top_cells(cc_cell, n)
        for top_cell_left, top_cell_right in adjacent_top_pairs:
            # Compute the k-th component of rook field w.r.t. the top cells
            rook_comp_left = self.rook_field_component(cc_cell, top_cell_left, k)
            rook_comp_right = self.rook_field_component(cc_cell, top_cell_right, k)
            if rook_comp_left != rook_comp_right:
                # Regulation is active
                return True
        return False

    def active_regulation_pair(self, cc_face, cc_coface, n, k):
        """Return True if the inessential direction n of cc_coface actively regulates
        the direction k at (cc_face, cc_coface), that is, if there are two n-adjacent
        top cells of cc_coface on which the k-th component of the rook field of cc_face
        disagree. The function active_regulation(cc_cell, n, k) is just a particular
        case: active_regulation_pair(cc_cell, cc_cell, n, k).
        """
        # Get list of pairs of n-adjacent top cells of cc_coface
        adjacent_top_pairs = self.adjacent_top_cells(cc_coface, n)
        for top_cell_left, top_cell_right in adjacent_top_pairs:
            # Compute the k-th component of rook field at cc_face w.r.t. the top cells
            rook_comp_left = self.rook_field_component(cc_face, top_cell_left, k)
            rook_comp_right = self.rook_field_component(cc_face, top_cell_right, k)
            if rook_comp_left != rook_comp_right:
                # Regulation is active
                return True
        return False

    def active_regulation_map(self, cc_cell):
        """Memoized wrapper around :meth:`compute_active_regulation_map`."""
        cached = self._reg_map_cache.get(cc_cell)
        if cached is None:
            cached = self.compute_active_regulation_map(cc_cell)
            self._reg_map_cache[cc_cell] = cached
        return cached

    def compute_active_regulation_map(self, cc_cell):
        """Return the active regulation map o_xi of cc_cell.

        Definition `def:active_regulation` (RookFields6.tex) requires both the
        regulating direction n and its target m to be inessential, giving the
        typed map o_xi : Act(xi) -> J_i(xi).  The superseded definition let the
        target range over all N directions; `legacy=True` restores that.
        """
        coords = self.cubical_complex.coordinates(cc_cell)
        # Get the interior (non-boundary) inessential directions
        inessential = self.inessential_directions(cc_cell)
        iness_inter = [n for n in inessential if coords[n] > 0 and coords[n] < self.limits[n]]
        # Compare all targets at once. A change in either sign mask
        # detects a change between -1, 0 and +1. The previous comprehension
        # retained the last (highest numbered) target for each regulator.
        targets = self.top_shape
        if not self.legacy:
            targets ^= self.cubical_complex.cell_shape(cc_cell)
        active_reg_map = {}
        for n in iness_inter:
            changed = 0
            for a, b in self.adjacent_top_cells(cc_cell, n):
                neg_a, pos_a = self._rook_masks(cc_cell, a)
                neg_b, pos_b = self._rook_masks(cc_cell, b)
                changed |= (neg_a ^ neg_b) | (pos_a ^ pos_b)
            if changed & targets:
                active_reg_map[n] = (changed & targets).bit_length() - 1
        return active_reg_map

    def flow_direction_top_cell(self, cc_face, cc_coface, cc_top_cell):
        """Return the flow direction between cc_face and cc_coface
        with respect to the top cell cc_top_cell. The cells are assumed
        to have the following face relations: cc_face < cc_coface <= cc_top_cell.
        The return value is: -1 if the flow cc_coface -> cc_face is transverse
        (cc_face is an exit face of cc_coface with respect to cc_top_cell);
        +1 if the flow cc_face -> cc_coface is transverse (cc_face is an
        entrance face of cc_coface with respect to cc_top_cell); 0 if there
        is not a transverse flow direction with respect to cc_top_cell.
        """
        face_coords = self.cubical_complex.coordinates(cc_face)
        top_cell_coords = self.cubical_complex.coordinates(cc_top_cell)
        # face_inessential = self.inessential_directions(cc_face)
        # coface_essential = self.essential_directions(cc_coface)
        # # Directions essential for cc_coface and inessential for cc_face
        # ext_directions = set(coface_essential).intersection(face_inessential)
        face_shape = self.cubical_complex.cell_shape(cc_face)
        coface_shape = self.cubical_complex.cell_shape(cc_coface)
        # XOR shape (1 where cc_coface is 1 and cc_face is 0)
        xor_shape = coface_shape ^ face_shape
        # Directions essential for cc_coface and inessential for cc_face
        ext_directions = [n for n in range(self.dim) if xor_shape & (1 << n)]
        # Start with both True and update
        exit_face, entrance_face = True, True
        for n in ext_directions:
            # Get side of unique n-wall containing cc_face
            side = -1 if face_coords[n] == top_cell_coords[n] else 1
            if self.wall_label(cc_top_cell, n, side) == side:
                # Exit face for direction n
                entrance_face = False
            else:
                # Entrance face for direction n
                exit_face = False
            if not (exit_face or entrance_face):
                return 0
        if exit_face:
            return -1
        return 1

    def flow_direction(self, cc_cell1, cc_cell2):
        """Return the flow direction between cc_cell1 and cc_cell2. It assumes
        that one cell is a face of the other. The return value is -1 if the flow
        goes cc_cell2 -> cc_cell1 (cc_cell1 is an "exit face" of cc_cell2); it is
        +1 if the flow goes cc_cell1 -> cc_cell2 (cc_cell1 is an "entrance face"
        of cc_cell2); and it is 0 if there is not a transverse flow direction.
        """
        # Set face, coface, and face relation sign
        if cc_cell1 < cc_cell2:
            cc_face, cc_coface = cc_cell1, cc_cell2
            face_sign = 1
        else:
            cc_face, cc_coface = cc_cell2, cc_cell1
            face_sign = -1
        top_cells = self.top_star(cc_coface)
        # Parallel neighbors differ along one axis. Every incident top cell
        # agrees with the coface along that axis, so they see the same side.
        extension = self.cubical_complex.cell_shape(cc_face) ^ self.cubical_complex.cell_shape(cc_coface)
        if top_cells and extension and not (extension & (extension - 1)):
            n = extension.bit_length() - 1
            face_coord = self.cubical_complex.coordinates(cc_face)[n]
            coface_coord = self.cubical_complex.coordinates(cc_coface)[n]
            side = -1 if face_coord == coface_coord else 1
            bit = extension if side == -1 else extension << self.dim
            first = self._wall_mask(top_cells[0]) & bit
            for top in top_cells[1:]:
                if self._wall_mask(top) & bit != first:
                    return 0
            return -face_sign if first else face_sign
        # General face relations can have several extension directions.
        flow_data = [self.flow_direction_top_cell(cc_face, cc_coface, top) for top in top_cells]
        # cc_face is an exit face of cc_coface
        if all(k == -1 for k in flow_data):
            return -face_sign
        # cc_face is an entrance face of cc_coface
        if all(k == 1 for k in flow_data):
            return face_sign
        return 0

    def gradient_opaque_pair(self, cc_face, cc_coface):
        """Return a GO-pair for (cc_face, cc_coface) if one exists"""
        # Get the extension directions of cc_face into cc_coface
        ext_directions = self.extension_directions(cc_face, cc_coface)
        # No GO-pair if not a unique extension direction
        if len(ext_directions) != 1:
            return tuple()
        # Get the opaque direction of cc_face
        n_opaque = ext_directions[0]
        # Get the gradient inessential directions of cc_coface
        coface_gradient = self.gradient_directions(cc_coface)
        coface_inessential = self.inessential_directions(cc_coface)
        gradient_inessential = set(coface_gradient).intersection(coface_inessential)
        # No GO-pair if no gradient inessential directions
        if not gradient_inessential:
            return tuple()
        # Search for a direction that actively regulates n_opaque
        for n_grad in gradient_inessential:
            # Check if n_grad actively regulates n_opaque at (cc_face, cc_coface)
            if self.active_regulation_pair(cc_face, cc_coface, n_grad, n_opaque):
                # Found a GO-pair
                return n_grad, n_opaque
        # No GO-pairs found
        return tuple()

    def decision_wall(self, cc_face, cc_coface):
        """Return a decision wall for the pair (cc_face, cc_coface) if one exists"""
        # Compute a GO-pair for (cc_face, cc_coface)
        go_pair = self.gradient_opaque_pair(cc_face, cc_coface)
        # No decision wall if no GO-pair
        if not go_pair:
            return tuple()
        # Get gradient and opaque directions
        n_grad, n_opaque = go_pair
        # Get active regulation map of cc_face
        act_map = self.active_regulation_map(cc_face)
        # Get the opaque inessential directions of cc_face
        face_opaque = self.opaque_directions(cc_face)
        face_inessential = self.inessential_directions(cc_face)
        opaque_inessential = set(face_opaque).intersection(face_inessential)
        # Get the opaque inessential directions other than n_opaque
        opaque_others = opaque_inessential.difference({n_opaque})
        # Check for indecisive drift
        if any(act_map[n] in opaque_others and act_map[n] != n for n in act_map):
            # No indecisive drift
            return tuple()
        # Get one decision wall for cc_face, cc_coface
        face_coords = self.cubical_complex.coordinates(cc_face)
        coface_coords = self.cubical_complex.coordinates(cc_coface)
        # The back walls of `defn:back-walls` shift the coface base by 0 or 1 in
        # every inessential direction of cc_coface. They are cells of X only
        # when 1 <= v'_j <= K(j) for each such j; outside that range the shifted
        # coordinates leave the complex and cell_index would wrap to an
        # unrelated cell. Discard the pair rather than read the wrong wall.
        if not self.legacy:
            if any(not (1 <= coface_coords[j] <= self.num_thresholds[j])
                   for j in self.inessential_directions(cc_coface)):
                return tuple()
            # Condition (iii) of `defn:indecisive`
            if not self.lower_dimensional_consistency(cc_face, cc_coface, n_opaque):
                return tuple()
        # Pick one top cell to get decision wall
        face_top_star = self.top_star(cc_face)
        cc_face_top_cell = face_top_star[0]
        new_coords = coface_coords.copy()
        for n in self.inessential_directions(cc_coface):
            rook_n = self.rook_field_component(cc_face, cc_face_top_cell, n)
            new_coords[n] -= 1 if rook_n == 1 else 0
        # Get the top cell and the wall side defining the (n_opaque-wall) decision wall
        cc_new_top_cell = self.cubical_complex.cell_index(new_coords, self.top_shape)
        # The wall side is determined by cc_face and cc_coface (shift is uniform)
        wall_side = -1 if face_coords[n_opaque] == coface_coords[n_opaque] else 1
        return cc_new_top_cell, n_opaque, wall_side

    def back_wall_labels(self, cc_face, cc_coface, n_opaque):
        """Return the set of n_opaque-components of the rook field on the back
        walls of (cc_face, cc_coface) (`defn:back-walls`). A back wall shifts the
        coface base by (1 + r_n) / 2 in each inessential direction n of cc_coface,
        for every choice of r_n in R_n(cc_face). Back walls that are not cells of
        X (which happens only at bdy(X)) are skipped.
        """
        face_coords = self.cubical_complex.coordinates(cc_face)
        coface_coords = self.cubical_complex.coordinates(cc_coface)
        wall_side = -1 if face_coords[n_opaque] == coface_coords[n_opaque] else 1
        coface_inessential = self.inessential_directions(cc_coface)
        # R_n(cc_face) for each inessential direction n of cc_coface
        face_top_star = self.top_star(cc_face)
        rook_values = [sorted({self.rook_field_component(cc_face, cc_top_cell, n)
                               for cc_top_cell in face_top_star})
                       for n in coface_inessential]
        labels = set()
        for r in itertools.product(*rook_values):
            new_coords = list(coface_coords)
            for n, r_n in zip(coface_inessential, r):
                new_coords[n] -= 1 if r_n == 1 else 0
            if any(not (0 <= new_coords[k] <= self.num_thresholds[k]) for k in range(self.dim)):
                continue
            cc_top_cell = self.cubical_complex.cell_index(new_coords, self.top_shape)
            labels.add(self.wall_label(cc_top_cell, n_opaque, wall_side))
        return labels

    def covering_pair_labels(self, cc_cell, cc_cell2, n_opaque):
        """Return back_wall_labels of (cc_cell, cc_cell2) if the pair has a GO-pair
        with opaque direction n_opaque, and None otherwise (memoized)"""
        key = (cc_cell, cc_cell2, n_opaque)
        if key not in self._cover_labels_cache:
            labels = None
            if (self.extension_directions(cc_cell, cc_cell2) == [n_opaque] and
                    self.gradient_opaque_pair(cc_cell, cc_cell2)):
                labels = self.back_wall_labels(cc_cell, cc_cell2, n_opaque)
            self._cover_labels_cache[key] = labels
        return self._cover_labels_cache[key]

    def lower_dimensional_consistency(self, cc_face, cc_coface, n_opaque):
        """Return True if (cc_face, cc_coface) satisfies condition (iii) of
        `defn:indecisive`: if dim(xi) < N - 2, then for every pair (xi~, xi~') in
        X^(N-2) x X^(N-1) with a GO-pair (n~_g, n_o), xi <= xi~ and xi' <= xi~',
        the n_o-component of the rook field is the same on every back wall of
        (xi, xi') and of (xi~, xi~').
        """
        if self.cubical_complex.cell_dim(cc_face) >= self.dim - 2:
            return True
        coface_star = set(self.star(cc_coface))
        cover_labels = set()
        for cc_cell in self.star(cc_face):
            if self.cubical_complex.cell_dim(cc_cell) != self.dim - 2:
                continue
            for cc_cell2 in self.star(cc_cell):
                if self.cubical_complex.cell_dim(cc_cell2) != self.dim - 1 or cc_cell2 not in coface_star:
                    continue
                labels = self.covering_pair_labels(cc_cell, cc_cell2, n_opaque)
                if labels:
                    cover_labels |= labels
        # Vacuous if no covering pair has a back wall
        if not cover_labels:
            return True
        return len(cover_labels | self.back_wall_labels(cc_face, cc_coface, n_opaque)) == 1

    def decision_wall_direction(self, cc_cell1, cc_cell2):
        """Return the decision wall (if there is one) flow direction between
        cc_cell1 and cc_cell2. It assumes that one cell is a face of the other.
        The return value is -1 if the flow goes cc_cell2 -> cc_cell1 (cc_cell1
        is an "exit face" of cc_cell2); the return value it is +1 if the flow
        goes cc_cell1 -> cc_cell2 (cc_cell1 is an "entrance face" of cc_cell2);
        and it is 0 if there is no decision wall for cc_cell1, cc_cell2.
        """
        # Set face, coface, and face relation sign
        if cc_cell1 < cc_cell2:
            cc_face, cc_coface = cc_cell1, cc_cell2
            face_sign = 1
        else:
            cc_face, cc_coface = cc_cell2, cc_cell1
            face_sign = -1
        # Get decision wall for cc_face, cc_coface
        dec_wall = self.decision_wall(cc_face, cc_coface)
        if not dec_wall:
            return 0
        # Get decision wall components and check wall label direction
        cc_dec_wall_top_cell, n_opaque, side = dec_wall
        if self.wall_label(cc_dec_wall_top_cell, n_opaque, side) == side:
            # cc_face is an exit face of cc_coface
            return -face_sign
        # If level < 4 check if n_opaque regulates another direction at cc_face
        if self.level < 4:
            # Get active regulation map of cc_face
            act_map = self.active_regulation_map(cc_face)
            if n_opaque in act_map and act_map[n_opaque] != n_opaque:
                return 0
        # cc_face is an entrance face of cc_coface
        return face_sign

    def in_boundary(self, cc_cell):
        """Return True if cc_cell lies in bdy(X)"""
        coords = self.cubical_complex.coordinates(cc_cell)
        return any(coords[n] == 0 or coords[n] == self.limits[n]
                   for n in self.inessential_directions(cc_cell))

    def semi_opaque_cell(self, cc_cell):
        """Memoized wrapper around :meth:`compute_semi_opaque_cell`."""
        cached = self._semi_opaque_cache.get(cc_cell)
        if cached is None:
            cached = self.compute_semi_opaque_cell(cc_cell)
            self._semi_opaque_cache[cc_cell] = cached
        return cached

    def compute_semi_opaque_cell(self, cc_cell):
        """Return True if cc_cell is semi-opaque.

        Definition `defn:partially_opaque` asks for a cell in X \\ (X^(N) u bdy(X))
        whose regulation map is a bijection of Act(xi).  Checking only the
        bijection admits top cells vacuously (their regulation map is empty) and
        does not exclude the boundary; `legacy=True` restores that.
        """
        if not self.legacy:
            if self.cubical_complex.cell_dim(cc_cell) == self.dim:
                return False
            if self.in_boundary(cc_cell):
                return False
        # Get active regulation map of cc_cell
        act_reg_map = self.active_regulation_map(cc_cell)
        # Check if regulation map is a bijection onto its domain
        return set(act_reg_map.keys()) == set(act_reg_map.values())

    def cycle_decomposition(self, reg_map):
        """Return a cycle decomposition of a permutation reg_map"""
        # Make a copy of reg_map
        perm_dict = dict(reg_map)

        def extract_cycle(perm):
            """Extract cycle from permutation"""
            # Pop item as a list [key, value]
            cycle = list(perm.popitem())
            # While last item in perm
            while cycle[-1] in perm:
                # Given key pop item and return value
                cycle.append(perm.pop(cycle[-1]))
            return cycle[:-1]

        # Get a list of cycles
        cycle_decomp = []
        while perm_dict:
            cycle_decomp.append(extract_cycle(perm_dict))
        return cycle_decomp

    def lap_number(self, cc_cell, cc_top_cell, cycle):
        """Compute lap number of cc_cell with respect to cycle at cc_top_cell"""
        cycle_len = len(cycle)
        # Transform cycle into a dictionary
        cycle_dict = {cycle[k]: cycle[(k + 1) % cycle_len] for k in range(cycle_len)}
        # Get cell coords and top cell to evaluate rook field
        cell_coords = self.cubical_complex.coordinates(cc_cell)
        top_cell_coords = self.cubical_complex.coordinates(cc_top_cell)
        top_cell_rook = self.cubical_complex.cell_index(cell_coords, self.top_shape)
        lap_num = 0
        for n in cycle_dict:
            sigma_n = cycle_dict[n]
            # Get left wall label and cell side components n and sigma_n
            left_wall_label = self.wall_label(top_cell_rook, sigma_n, -1)
            side_sigma_n = -1 if cell_coords[sigma_n] == top_cell_coords[sigma_n] else 1
            side_n = -1 if cell_coords[n] == top_cell_coords[n] else 1
            # Count number of negative directions
            if left_wall_label * side_sigma_n * side_n < 0:
                lap_num += 1
        return lap_num

    def unstable_cells(self, cc_cell, non_trivial_cycles):
        """Compute unstable cells of cc_cell with respect to non-trivial cycles"""
        cell_star = self.star(cc_cell)
        cell_dim = self.cubical_complex.cell_dim(cc_cell)
        # Get cofaces of co-dimension 2 or more of cc_cell
        star_codim2 = [cell for cell in cell_star if self.cubical_complex.cell_dim(cell) > cell_dim + 1]
        unst_cells = []
        for cc_coface in star_codim2:
            # Get list of unstable cells
            coface_top_star = self.top_star(cc_coface)
            for cycle in non_trivial_cycles:
                # Check if extension directions are contained in the cycle
                ext_directions = set(self.extension_directions(cc_cell, cc_coface))
                if not ext_directions.issubset(cycle):
                    continue
                cycle_len = len(cycle)
                # Add cell to unstable cell list if lap number condition is valid
                if all(2 * self.lap_number(cc_cell, top_cell, cycle) < cycle_len for top_cell in coface_top_star):
                    unst_cells.append(cc_coface)
        return unst_cells

    def cyclic_extension_direction(self, cc_cell1, cc_cell2):
        """Return the flow direction between cc_cell1 and cc_cell2 if there is one.
        It assumes that one cell is a face of the other. The return value is -1 if
        the flow goes cc_cell2 -> cc_cell1 (cc_cell1 is an "exit face" of cc_cell2);
        the return value it is +1 if the flow goes cc_cell1 -> cc_cell2 (cc_cell1
        is an "entrance face" of cc_cell2); and it is 0 if there is no flow direction
        between cc_cell1 and cc_cell2. If there is a flow direction, the flow always
        goes from cc_coface -> cc_face. It also return a list of unstable cells of
        the target cell, that is, a list of unstable cells of of cc_face.
        """
        # Set face, coface, and face relation sign
        if cc_cell1 < cc_cell2:
            cc_face, cc_coface = cc_cell1, cc_cell2
            face_sign = 1
        else:
            cc_face, cc_coface = cc_cell2, cc_cell1
            face_sign = -1
        # Return 0 if cc_face is not semi-opaque
        if not self.semi_opaque_cell(cc_face):
            return 0, []
        # Get active regulation map and cycle decomposition
        act_reg_map = self.active_regulation_map(cc_face)
        cycle_decomp = self.cycle_decomposition(act_reg_map)
        # Get list of non-trivial cycles
        non_trivial_cycles = [cycle for cycle in cycle_decomp if len(cycle) > 1]
        # Get the unique extension direction (cells have co-dim 1)
        ext_directions = self.extension_directions(cc_face, cc_coface)
        n_ext = ext_directions[0]
        for cycle in non_trivial_cycles:
            if n_ext in cycle:
                # Return flow direction and list of unstable cells of cc_face
                unst_cells = self.unstable_cells(cc_face, non_trivial_cycles)
                # Flow goes from cc_coface to cc_face
                return -face_sign, unst_cells
        return 0, []

    def parallel_neighbors(self, cell):
        """Get the set of left and right neighbors (including fringe) of cell
        in each dimension. Only getting the right neighbors (the left neighbors
        are commented out).
        """
        coords = self.blowup_complex.coordinates(cell)
        # left_right_neighbors = set()
        right_neighbors = set()
        for n in range(self.dim):
            # Get left and right neighbors in direction n
            # cell_left = cell - self.blowup_jump[n]
            cell_right = cell + self.blowup_jump[n]
            # If at boundary the left neighbor is a fringe cell
            # if coords[n] == 0:
            #     # Get the left n-face (left n-wall) of cell
            #     face_left = self.blowup_complex.left(cell, n)
            #     # The (fringe) left neighbor is the unique cell in topstar not equal cell
            #     [cell_left] = [c for c in self.blowup_complex.topstar(face_left) if c != cell]
            # If at boundary the right neighbor is a fringe cell
            # Subtract 1 from blowup_grid_size because of fringe layer
            if coords[n] == self.blowup_grid_size[n] - 1:
                # Get the right n-face (right n-wall) of cell
                face_right = self.blowup_complex.right(cell, n)
                # The (fringe) right neighbor is the unique cell in topstar not equal cell
                [cell_right] = [c for c in self.blowup_complex.topstar(face_right) if c != cell]
            # Add cells to set of neighbors
            # left_right_neighbors.update([cell_left, cell_right])
            right_neighbors.add(cell_right)
        return right_neighbors

    def trivial_multivalued_map(self):
        """Compute the trivial multivalued map (F_0)"""
        # Just need to add edges (vertices are automatically added)
        for cell1 in self.blowup_complex(self.dim):
            # Add self edge if not fringe cell
            if not self.blowup_complex.rightfringe(cell1):
                self.digraph.add_edge(cell1, cell1)
            right_neighbors = self.parallel_neighbors(cell1)
            for cell2 in right_neighbors:
                # Add both edges unless source is non-fringe and target is a fringe cell
                if self.blowup_complex.rightfringe(cell1) or not self.blowup_complex.rightfringe(cell2):
                    self.digraph.add_edge(cell1, cell2)
                if self.blowup_complex.rightfringe(cell2) or not self.blowup_complex.rightfringe(cell1):
                    self.digraph.add_edge(cell2, cell1)

    def condition_3_1_direction(self, cc_cell1, cc_cell2):
        """Return the Condition 3.1 direction between cc_cell1 and cc_cell2.

        Condition 3.1 (`defn:Rule3.1`) removes xi -> xi' when the extension
        directions of the pair are contained in the support of a nontrivial
        cycle of the regulation map at the (semi-opaque) face. This is the
        removal only; the cells of U(xi) are added separately, because
        `defn:Rule3` unions them in unconditionally.
        """
        if cc_cell1 < cc_cell2:
            cc_face, cc_coface, face_sign = cc_cell1, cc_cell2, 1
        else:
            cc_face, cc_coface, face_sign = cc_cell2, cc_cell1, -1
        if not self.semi_opaque_cell(cc_face):
            return 0
        act_reg_map = self.active_regulation_map(cc_face)
        cycles = [c for c in self.cycle_decomposition(act_reg_map) if len(c) > 1]
        if not cycles:
            return 0
        ext_directions = set(self.extension_directions(cc_face, cc_coface))
        if any(ext_directions <= set(cycle) for cycle in cycles):
            return -face_sign
        return 0

    def add_unstable_cells(self):
        """Add the edges xi -> U(xi) of Condition 3.2 for every cell.

        `defn:Rule3` is F_3(xi) = ( F_2(xi) cap F_{3.1}(xi) ) u U(xi): the union
        is unconditional, so U(xi) is not reached through the pairwise cascade.
        """
        for cc_cell in self.cubical_complex:
            if self.cubical_complex.rightfringe(cc_cell):
                continue
            if not self.semi_opaque_cell(cc_cell):
                continue
            act_reg_map = self.active_regulation_map(cc_cell)
            cycles = [c for c in self.cycle_decomposition(act_reg_map) if len(c) > 1]
            if not cycles:
                continue
            cell = self.cubical2blowup(cc_cell)
            for cc_unstable in self.unstable_cells(cc_cell, cycles):
                self.digraph.add_edge(cell, self.cubical2blowup(cc_unstable))

    def compute_paper_multivalued_map(self):
        """Compute F_i as an intersection of refinements, then a union with U.

            def:Rule2    F_2 = F_1 cap F_{2.1}
            defn:Rule3   F_3 = ( F_2 cap F_{3.1} ) u U
            def:Rule4    F_4 = ( F_1 cap F_{3.1} cap F_{4.1} ) u U

        Each condition is evaluated independently and an edge survives only if
        no condition removes it, which is what "maximal refinement satisfying
        the condition" means. The alternative first-match cascade stops at the
        first condition that orients a pair.
        """
        use_decision_wall = self.level > 1
        use_cycles = self.level > 2
        # Each top cell is visited as the right neighbor of several cells.
        # Map its coordinates once. Missing entries denote the fringe, whose
        # only transitions here are outgoing (including to other fringe cells).
        cubical = {cell: self.blowup2cubical(cell) for cell in self.blowup_complex(self.dim)
                   if not self.blowup_complex.rightfringe(cell)}
        for cell1 in self.blowup_complex(self.dim):
            cc_cell1 = cubical.get(cell1)
            # Condition 1.1: the self edge survives only at equilibrium cells
            if self.self_edges and cc_cell1 is not None and self.equilibrium_cell(cc_cell1):
                self.digraph.add_edge(cell1, cell1)
            for cell2 in self.parallel_neighbors(cell1):
                cc_cell2 = cubical.get(cell2)
                if cc_cell1 is None:
                    self.digraph.add_edge(cell1, cell2)
                if cc_cell2 is None:
                    self.digraph.add_edge(cell2, cell1)
                if cc_cell1 is None or cc_cell2 is None:
                    continue
                flow = self.flow_direction(cc_cell1, cc_cell2)
                verdicts = [flow]
                # Condition 2.1 applies only to pairs of D(Phi), and every
                # GO-pair leaves an F_1 double edge -- the argument of
                # `cor:F2-well-defined`. So the decision wall cannot fire on a
                # pair F_1 has already oriented, and evaluating it there is
                # wasted work; in six dimensions that is the dominant cost.
                # `strict_intersection` disables the skip and asserts it.
                if use_decision_wall and (flow == 0 or self.strict_intersection):
                    decision = self.decision_wall_direction(cc_cell1, cc_cell2)
                    if flow != 0 and decision not in (0, flow):
                        raise AssertionError(
                            'Condition 2.1 contradicted F_1 at '
                            f'({cc_cell1}, {cc_cell2}): {flow} vs {decision}'
                        )
                    verdicts.append(decision)
                if use_cycles:
                    verdicts.append(self.condition_3_1_direction(cc_cell1, cc_cell2))
                # -1 removes cell1 -> cell2; +1 removes cell2 -> cell1
                remove_forward = any(v == -1 for v in verdicts)
                remove_backward = any(v == 1 for v in verdicts)
                if remove_forward and remove_backward:
                    continue
                if not remove_forward:
                    self.digraph.add_edge(cell1, cell2)
                if not remove_backward:
                    self.digraph.add_edge(cell2, cell1)
        if use_cycles:
            self.add_unstable_cells()

    def compute_multivalued_map(self):
        """Compute the multivalued map (digraph) on top cells of the blowup complex"""
        # Compute trivial map for level 0
        if self.level == 0:
            self.trivial_multivalued_map()
            return
        # Use the definitions as stated unless legacy semantics were requested
        if not self.legacy:
            # Two bits per axis must fit a uint32. Keep the scalar rule
            # checks for strict validation and subclasses overriding the rules.
            if (type(self) is CubicalBlowupGraph and not self.strict_intersection and self.dim <= 16
                    and self.blowup_complex.size(self.dim) >= _MIN_PACKED_CELLS):
                _packed_map(self)
                return
            self.compute_paper_multivalued_map()
            return
        # Add edges corresponding to level 1 (multivalued map F_1)
        # Just need to add edges (vertices are automatically added)
        for cell1 in self.blowup_complex(self.dim):
            # Get corresponding cubical complex cell
            cc_cell1 = self.blowup2cubical(cell1)
            # Add self edge if equilibrium cell and flag is set
            if self.self_edges and self.equilibrium_cell(cc_cell1):
                self.digraph.add_edge(cell1, cell1)
            right_neighbors = self.parallel_neighbors(cell1)
            for cell2 in right_neighbors:
                # Always add edges from fringe cells
                if self.blowup_complex.rightfringe(cell1):
                    self.digraph.add_edge(cell1, cell2)
                if self.blowup_complex.rightfringe(cell2):
                    self.digraph.add_edge(cell2, cell1)
                if self.blowup_complex.rightfringe(cell1) or self.blowup_complex.rightfringe(cell2):
                    continue
                # Get corresponding cubical complex cell
                cc_cell2 = self.blowup2cubical(cell2)
                # Get flow direction and add edge corresponding to F_1
                flow_dir = self.flow_direction(cc_cell1, cc_cell2)
                if flow_dir == -1:
                    self.digraph.add_edge(cell2, cell1)
                    continue
                if flow_dir == 1:
                    self.digraph.add_edge(cell1, cell2)
                    continue
                # Add edge corresponding to F_2 or F_4 if level >= 2 or level == 4
                if self.level > 1:
                    # Get decision wall flow direction and add edge
                    flow_dir = self.decision_wall_direction(cc_cell1, cc_cell2)
                    if flow_dir == -1:
                        self.digraph.add_edge(cell2, cell1)
                        continue
                    if flow_dir == 1:
                        self.digraph.add_edge(cell1, cell2)
                        continue
                # Add edges corresponding to F_3 if level >= 3
                if self.level > 2:
                    # Get cyclic extension flow direction and unstable cells and add edges
                    flow_dir, unst_cells = self.cyclic_extension_direction(cc_cell1, cc_cell2)
                    if flow_dir == -1:
                        self.digraph.add_edge(cell2, cell1)
                        for cc_cell in unst_cells:
                            cell_unst = self.cubical2blowup(cc_cell)
                            self.digraph.add_edge(cell1, cell_unst)
                        continue
                    if flow_dir == 1:
                        self.digraph.add_edge(cell1, cell2)
                        for cc_cell in unst_cells:
                            cell_unst = self.cubical2blowup(cc_cell)
                            self.digraph.add_edge(cell2, cell_unst)
                        continue
                # Add double edges if get to here
                self.digraph.add_edge(cell1, cell2)
                self.digraph.add_edge(cell2, cell1)
