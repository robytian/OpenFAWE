"""Lifting surfaces carried by a modal structure (OF-0012 addendum 18): which structural node each leading-edge point,
trailing-edge point and panel belongs to, the deformed surfaces, the panels' elastic velocity, and the panels' loads as
nodal loads and generalised forces. Needs numpy only; the structure is a ``structure.modal.ModalBasis``.

Axes: the structure in KiteFAST's MIP axes (x forward, y to the right wing, z down), the surfaces in OpenFAWE body axes
(x aft, y to the right wing, z up), both with the origin at the MIP; FLIP = diag(-1, 1, -1) between them is a proper
rotation, so displacements, rotations, forces and moments all turn alike.

The maps (after addendum 14's A4; addendum 18 and its supplement 1):

* every leading-edge and trailing-edge point belongs to the nearest node of its own component (found once, on the
  undeformed surfaces with no control deflection, and used by index from then on);
* an edge point moves with its node as a rigid body, linearly: p' = p + u + theta x (p - r). The modal model is linear,
  and the velocity and the generalised forces below are the same linear map - a rotation theta therefore lengthens an
  arm by theta^2/2, the model's limit;
* a point of a panel at the chord fraction c is the fixed combination of the panel's four corner points that ``Wing``
  itself uses - (1 - f)((1 - c) LE_j + c TE_j) + f((1 - c) LE_j+1 + c TE_j+1), f the load point's place between the two
  edges, c = 1/4 for the load point and 3/4 for the control point - and its elastic velocity is the same combination
  of the corners' velocities, each corner with its own node: u' + theta' x (corner - (r + u));
* the transpose for the loads: a panel's force is shared among its four corners with those weights, each share going
  to the corner's node as a force and the moment (corner - (r + u)) x share (the arm about the moved node); its couple
  goes to the four nodes with the same weights. The resultant force and the moment about the origin are kept exactly,
  and Q_i is the loads' work on mode i - the work the geometry's own motion would do.

(Supplement 1: a panel moving with the one node nearest to its load point - A4's transfer - is first-order wrong for
points far from the beam axis, where the displacement is rotation times arm: the M600's pylons.)

Second-order kinematics (addendum 21, B5-K; ``kinematics="second"`` with the structure's ``tree``; without it nothing
below is used and the linear maps above are as they were):

* the structure is a tree of segments, each from a node to the node before it on the way from the root (the MIP node);
  a segment d turns with the mean rotation of its two ends, theta_e, as a finite rotation, and the part the linear
  displacement already holds is taken off: w_e = R(theta_e) d - d - theta_e x d. A node's second-order displacement u2
  is the sum of w_e along its way from the root - an inextensible chain, exact for a shear-rigid beam in plane bending;
* an edge point turns with its node by the finite rotation: p' = r + u + u2 + R(theta)(p - r);
* the velocity is that geometry's exact derivative - the nodes' u' + u2', their angular velocity T(theta) theta' (T the
  rotation vector's tangent operator) - and the generalised forces its transpose: the nodal moments (about the moved
  nodes) become T(theta)^T M plus, for every segment, the moment T(theta_e)^T((R(theta_e) d) x N) - d x N of the force
  N carried by it (the sum of the nodal forces beyond it), half to each end - the work of an axial force on a bent
  beam, the geometric stiffness.
The modes' mass and stiffness stay the linear ones (no second-order inertia), and u2 is referred to the root node.
"""
import numpy as np

from ..aero.aircraft import WingAssembly
from ..aero.wing import Wing

FLIP = np.array([-1.0, 1.0, -1.0])
# surface name -> the structure's component, or (port, starboard) for a surface that crosses the plane of symmetry
M600_SURFACE_COMPONENTS = {
    "Wing": ("wing_port", "wing_starboard"),
    "Horizontal tail": ("horizontal_stabilizer_port", "horizontal_stabilizer_starboard"),
    "Vertical tail": "vertical_stabilizer",
    "Pylon 1": "pylon_port_2", "Pylon 2": "pylon_port_1", "Pylon 3": "pylon_starboard_1", "Pylon 4": "pylon_starboard_2"}
KINEMATICS = ("linear", "second")
TREE_FORMAT = "openfawe-structure-tree-1"
_SMALL = 0.1                                            # below this angle squared (phi - sin phi)/phi^3 is its series


def _coefficients(theta):
    """sin(phi)/phi, (1 - cos(phi))/phi^2 and (phi - sin(phi))/phi^3 of the rotation vectors ``theta`` [..., 3]. The
    first two through sinc (no cancellation at any angle); the third by its series where the closed form cancels."""
    x = np.einsum("...c,...c->...", theta, theta)
    phi = np.sqrt(x)
    s1 = np.sinc(phi/np.pi)
    s2 = 0.5*np.sinc(phi/(2.0*np.pi))**2
    small = x < _SMALL
    safe = np.where(small, 1.0, phi)
    s3 = np.where(small, 1.0/6.0 - x/120.0 + x**2/5040.0 - x**3/362880.0 + x**4/39916800.0, (safe - np.sin(safe))/safe**3)
    return s1, s2, s3


def rotate(theta, vectors):
    """R(theta) v, the finite rotation (Rodrigues) of the rotation vectors ``theta`` [..., 3]."""
    theta, vectors = np.asarray(theta, dtype=float), np.asarray(vectors, dtype=float)
    s1, s2, _ = _coefficients(theta)
    first = np.cross(theta, vectors)
    return vectors + s1[..., None]*first + s2[..., None]*np.cross(theta, first)


def tangent(theta, vectors, transpose=False):
    """T(theta) v, T = I + (1 - cos phi)/phi^2 [theta]x + (phi - sin phi)/phi^3 [theta]x^2 - the angular velocity of
    R(theta) is T(theta) theta'; ``transpose``: T^T v."""
    theta, vectors = np.asarray(theta, dtype=float), np.asarray(vectors, dtype=float)
    _, s2, s3 = _coefficients(theta)
    first = np.cross(theta, vectors)
    return vectors + (-s2 if transpose else s2)[..., None]*first + s3[..., None]*np.cross(theta, first)


def structure_tree(source, basis):
    """The parent row of every node of ``basis`` (-1 at the root) from a tree file (``b5k_tree.py``; a path or the
    loaded mapping): the file's labels must be the basis's."""
    import json
    from pathlib import Path
    data = json.loads(Path(source).read_text(encoding="utf-8")) if isinstance(source, (str, Path)) else dict(source)
    if data.get("format") != TREE_FORMAT:
        raise ValueError(f"not a structure tree of the format {TREE_FORMAT}")
    labels = [int(v) for v in np.asarray(basis.labels).tolist()]
    if [int(v) for v in data["labels"]] != labels:
        raise ValueError("the tree's node labels are not the modal basis's")
    row = {label: k for k, label in enumerate(labels)}
    try:
        return np.array([-1 if parent is None else row[int(parent)] for parent in data["parent"]], dtype=int)
    except KeyError as error:
        raise ValueError(f"the tree names the node {error.args[0]}, which the basis does not have") from None


class FlexibleSurfaces:
    """The surfaces of ``assembly`` (undeformed, no control deflection; body axes) on the structure ``basis``.

    ``components``: surface name -> component name, or a (port, starboard) pair chosen by the sign of a point's y.
    ``max_distance_m``: a point farther than this from its node is an error (wrong axes or a wrong component).
    ``kinematics``: "linear" (the default, addendum 18) or "second" (addendum 21), which needs ``tree`` - the parent
    row of every node, -1 at the root (``structure_tree``)."""

    def __init__(self, basis, assembly, components=None, max_distance_m=3.0, tree=None, kinematics="linear"):
        if kinematics not in KINEMATICS:
            raise ValueError(f"kinematics is one of {KINEMATICS}")
        components = M600_SURFACE_COMPONENTS if components is None else dict(components)
        missing = [name for name in assembly.names if name not in components]
        if missing:
            raise ValueError(f"no structural component is given for the surfaces {missing}")
        components = {name: components[name] for name in assembly.names}           # only the surfaces that are here
        self.basis = basis
        self.names = tuple(assembly.names)
        self.nodes = np.asarray(basis.positions, dtype=float)*FLIP                 # [nodes, 3], body axes
        self.shape_u = np.asarray(basis.translation, dtype=float)*FLIP             # [modes, nodes, 3]
        self.shape_r = np.asarray(basis.rotation, dtype=float)*FLIP
        self._component_rows = {}
        kinds = np.asarray(basis.components).astype(str)
        for value in components.values():
            for component in ((value,) if isinstance(value, str) else tuple(value)):
                rows = np.flatnonzero(kinds == component)
                if not len(rows):
                    raise ValueError(f"the structure has no component {component!r}")
                self._component_rows[component] = rows
        self.components = components
        self.max_distance_m = float(max_distance_m)
        self.edge_counts = tuple(len(w.leading_edge) for w in assembly.wings)
        self.panel_counts = tuple(w.panels for w in assembly.wings)
        self.le_owner, self.te_owner, corners = [], [], []
        for name, wing in zip(assembly.names, assembly.wings):
            le, te = self._nearest(name, wing.leading_edge), self._nearest(name, wing.trailing_edge)
            self.le_owner.append(le)
            self.te_owner.append(te)
            corners.append(np.column_stack([le[:-1], te[:-1], le[1:], te[1:]]))
        self.corner_owner = np.concatenate(corners)                                # [panels, 4]: LE_j, TE_j, LE_j+1, TE_j+1
        self.panels = len(self.corner_owner)
        self.kinematics = kinematics
        self.second = kinematics == "second"
        if self.second:
            self._set_tree(tree)

    def _set_tree(self, tree):
        if tree is None:
            raise ValueError("the second-order kinematics need the structure's tree")
        parent = np.asarray(tree, dtype=int)
        count = len(self.nodes)
        if parent.shape != (count,) or np.any(parent < -1) or np.any(parent >= count) or np.count_nonzero(parent == -1) != 1:
            raise ValueError("the tree is one parent row a node, -1 at exactly one root")
        path = np.zeros((count, count))                 # path[n, m] = 1: the segment that ends at m is on n's way from the root
        for node in range(count):
            here, steps = node, 0
            while parent[here] != -1:
                path[node, here] = 1.0
                here, steps = int(parent[here]), steps + 1
                if steps > count:
                    raise ValueError("the tree has a loop")
        self.parent = parent
        self._before = np.where(parent == -1, np.arange(count), parent)             # the root's own row for the root
        self._segment = self.nodes - self.nodes[self._before]                       # zero at the root
        self._path = path

    # ----- who belongs to whom --------------------------------------------------------------------------------------
    def component_of(self, surface, y):
        value = self.components[surface]
        return value if isinstance(value, str) else value[1 if y >= 0.0 else 0]

    def _nearest(self, surface, points):
        points = np.asarray(points, dtype=float)
        out = np.empty(len(points), dtype=int)
        for k, point in enumerate(points):
            rows = self._component_rows[self.component_of(surface, point[1])]
            distance = np.linalg.norm(self.nodes[rows] - point, axis=1)
            best = int(np.argmin(distance))
            if distance[best] > self.max_distance_m:
                raise ValueError(f"a point of '{surface}' at {point.tolist()} is {distance[best]:.2f} m from the nearest node "
                                 f"of {self.component_of(surface, point[1])} (more than {self.max_distance_m} m)")
            out[k] = rows[best]
        return out

    def node_of(self, component, position):
        """The row of the node of ``component`` nearest to ``position`` (body axes) - for a point load."""
        kinds = np.asarray(self.basis.components).astype(str)
        rows = np.flatnonzero(kinds == component)
        if not len(rows):
            raise ValueError(f"the structure has no component {component!r}")
        return int(rows[np.argmin(np.linalg.norm(self.nodes[rows] - np.asarray(position, dtype=float), axis=1))])

    # ----- the nodes' motion ----------------------------------------------------------------------------------------
    def displacement(self, q):
        """The nodes' displacement and rotation vector [nodes, 3] (body axes) at the modal coordinates ``q``; the first
        len(q) modes are used."""
        q = np.asarray(q, dtype=float)
        if q.ndim != 1 or not 1 <= len(q) <= self.basis.modes:
            raise ValueError(f"1 to {self.basis.modes} modal coordinates")
        return np.einsum("i,ikc->kc", q, self.shape_u[:len(q)]), np.einsum("i,ikc->kc", q, self.shape_r[:len(q)])

    def relative(self, u, theta, node):
        """(u, theta) as seen from the node ``node`` (a row): its rigid-body motion taken off, linearly."""
        u, theta = np.asarray(u, dtype=float), np.asarray(theta, dtype=float)
        return u - u[node] - np.cross(theta[node], self.nodes - self.nodes[node]), theta - theta[node]

    # ----- second-order kinematics (addendum 21) --------------------------------------------------------------------
    def second_order(self, theta):
        """The nodes' second-order displacement [nodes, 3] at the rotation vectors ``theta``: along each node's way
        from the root the segments turned finitely, their linear part taken off."""
        mean = 0.5*(np.asarray(theta, dtype=float) + np.asarray(theta, dtype=float)[self._before])
        return self._path@(rotate(mean, self._segment) - self._segment - np.cross(mean, self._segment))

    def total(self, u, theta):
        """The nodes' whole displacement: the linear ``u`` itself, or with the second-order part."""
        return u if not self.second else np.asarray(u, dtype=float) + self.second_order(theta)

    def total_rate(self, u_rate, theta, theta_rate):
        """The rate of ``total``: the linear ``u_rate`` itself, or with the second-order part's rate."""
        if not self.second:
            return u_rate
        theta, theta_rate = np.asarray(theta, dtype=float), np.asarray(theta_rate, dtype=float)
        mean, rate = 0.5*(theta + theta[self._before]), 0.5*(theta_rate + theta_rate[self._before])
        return np.asarray(u_rate, dtype=float) + self._path@(np.cross(tangent(mean, rate), rotate(mean, self._segment))
                                                             - np.cross(rate, self._segment))

    def spin(self, theta, theta_rate):
        """The nodes' angular velocity: the rotation vectors' rate itself, or T(theta) theta'."""
        return theta_rate if not self.second else tangent(theta, theta_rate)

    def modal_moments(self, F, M, theta):
        """The nodal moments the modes' rotations work on: ``M`` (about the moved nodes) itself, or - second order -
        T(theta)^T M and every segment's moment of the force it carries, half to each of its ends."""
        if not self.second:
            return M
        F, theta = np.asarray(F, dtype=float), np.asarray(theta, dtype=float)
        mean = 0.5*(theta + theta[self._before])
        carried = self._path.T@F                        # by the segment's outer node: the nodal forces beyond it
        segment = (tangent(mean, np.cross(rotate(mean, self._segment), carried), transpose=True)
                   - np.cross(self._segment, carried))
        out = tangent(theta, np.asarray(M, dtype=float), transpose=True) + 0.5*segment
        np.add.at(out, self._before, 0.5*segment)       # the root's own segment is zero
        return out

    # ----- the deformed surfaces ------------------------------------------------------------------------------------
    def _check(self, assembly):
        if tuple(assembly.names) != self.names or tuple(len(w.leading_edge) for w in assembly.wings) != self.edge_counts:
            raise ValueError("these are not the surfaces the map was made for")

    def deformed(self, assembly, u, theta):
        """``assembly`` (body axes; the period's, control deflections applied) with every edge point moved with its
        node: p' = p + u + theta x (p - r); second order: p' = r + u + R(theta)(p - r), ``u`` the nodes' whole
        displacement (``total``)."""
        self._check(assembly)
        u, theta = np.asarray(u, dtype=float), np.asarray(theta, dtype=float)
        wings = []
        for wing, le_owner, te_owner in zip(assembly.wings, self.le_owner, self.te_owner):
            if self.second:
                le = self.nodes[le_owner] + u[le_owner] + rotate(theta[le_owner], wing.leading_edge - self.nodes[le_owner])
                te = self.nodes[te_owner] + u[te_owner] + rotate(theta[te_owner], wing.trailing_edge - self.nodes[te_owner])
            else:
                le = wing.leading_edge + u[le_owner] + np.cross(theta[le_owner], wing.leading_edge - self.nodes[le_owner])
                te = wing.trailing_edge + u[te_owner] + np.cross(theta[te_owner], wing.trailing_edge - self.nodes[te_owner])
            wings.append(Wing(le, te, wing.camber_x, wing.camber_offset_m))
        return WingAssembly(tuple(wings), assembly.names)

    # ----- the panels' points as combinations of their corners ------------------------------------------------------
    def corners(self, assembly):
        """The four corner points of every panel [panels, 4, 3] (LE_j, TE_j, LE_j+1, TE_j+1) and the load points' place
        between the two edges [panels] (``Wing``'s interpolation of the bound line)."""
        self._check(assembly)
        points, fractions = [], []
        for wing in assembly.wings:
            le, te = wing.leading_edge, wing.trailing_edge
            points.append(np.stack([le[:-1], te[:-1], le[1:], te[1:]], axis=1))
            fractions.append((wing.cp_span - wing.span[:-1])/np.diff(wing.span))
        return np.concatenate(points), np.concatenate(fractions)

    @staticmethod
    def weights(fractions, chord_fraction):
        """The corners' weights [panels, 4] of the point at ``chord_fraction`` of the chord."""
        f, c = np.asarray(fractions, dtype=float), float(chord_fraction)
        return np.column_stack([(1.0 - f)*(1.0 - c), (1.0 - f)*c, f*(1.0 - c), f*c])

    def points(self, assembly, chord_fraction=0.25):
        """The panels' points at a chord fraction [panels, 3]: the load points at 1/4, the control points at 3/4."""
        corners, fractions = self.corners(assembly)
        return np.einsum("jc,jcx->jx", self.weights(fractions, chord_fraction), corners)

    def _arms(self, corners, u):
        """From each corner's (moved) node to the corner [panels, 4, 3]."""
        return corners - (self.nodes[self.corner_owner] + np.asarray(u, dtype=float)[self.corner_owner])

    # ----- velocity and loads ---------------------------------------------------------------------------------------
    def velocity(self, assembly, u, u_rate, theta_rate, chord_fraction=0.25):
        """The elastic velocity [panels, 3] of the panels' points at ``chord_fraction`` on the (deformed) ``assembly``
        (body axes): the corners' velocities, each with its own node, combined as the points are."""
        corners, fractions = self.corners(assembly)
        owner = self.corner_owner
        each = np.asarray(u_rate, dtype=float)[owner] + np.cross(np.asarray(theta_rate, dtype=float)[owner], self._arms(corners, u))
        return np.einsum("jc,jcx->jx", self.weights(fractions, chord_fraction), each)

    def nodal_loads(self, assembly, u, panel_force, panel_couple=None):
        """The panels' forces (at the load points of the deformed ``assembly``) and couples, body axes, as nodal forces
        and moments [nodes, 3] - the transpose of ``velocity`` at the load points."""
        force = np.asarray(panel_force, dtype=float)
        if force.shape != (self.panels, 3):
            raise ValueError(f"one force a panel ({self.panels}) is needed")
        corners, fractions = self.corners(assembly)
        weights = self.weights(fractions, 0.25)
        share = weights[:, :, None]*force[:, None, :]                               # [panels, 4, 3]
        moment = np.cross(self._arms(corners, u), share)
        if panel_couple is not None:
            couple = np.asarray(panel_couple, dtype=float)
            if couple.shape != (self.panels, 3):
                raise ValueError(f"one couple a panel ({self.panels}) is needed")
            moment = moment + weights[:, :, None]*couple[:, None, :]
        F, M = np.zeros_like(self.nodes), np.zeros_like(self.nodes)
        np.add.at(F, self.corner_owner.ravel(), share.reshape(-1, 3))
        np.add.at(M, self.corner_owner.ravel(), moment.reshape(-1, 3))
        return F, M

    def point_load(self, node, position, u, force, moment=None):
        """A force (and moment) at ``position`` (body axes) as the nodal force and moment of the node ``node``."""
        force = np.asarray(force, dtype=float)
        arm = np.asarray(position, dtype=float) - (self.nodes[node] + np.asarray(u, dtype=float)[node])
        F, M = np.zeros_like(self.nodes), np.zeros_like(self.nodes)
        F[node] = force
        M[node] = np.cross(arm, force) + (0.0 if moment is None else np.asarray(moment, dtype=float))
        return F, M

    def carried_point_load(self, node, place, theta, force, moment=None):
        """A force (and moment) on the point of the structure that is at ``place`` (body axes) when undeformed and is
        carried by the node ``node``: the nodal force and the moment about the moved node - the arm turned with the
        node (second order), or the undeformed arm."""
        force = np.asarray(force, dtype=float)
        arm = np.asarray(place, dtype=float) - self.nodes[node]
        if self.second:
            arm = rotate(np.asarray(theta, dtype=float)[node], arm)
        F, M = np.zeros_like(self.nodes), np.zeros_like(self.nodes)
        F[node] = force
        M[node] = np.cross(arm, force) + (0.0 if moment is None else np.asarray(moment, dtype=float))
        return F, M

    def generalised_force(self, F, M, modes=None):
        """Q [modes] of nodal forces and moments in body axes (the work on each mode); second order: the moments are
        ``modal_moments``'s."""
        count = self.basis.modes if modes is None else int(modes)
        return (np.einsum("ikc,kc->i", self.shape_u[:count], np.asarray(F, dtype=float))
                + np.einsum("ikc,kc->i", self.shape_r[:count], np.asarray(M, dtype=float)))

    def totals(self, F, M, u):
        """The nodal loads' sum: force, and moment about the origin (the nodes at their moved places)."""
        place = self.nodes + np.asarray(u, dtype=float)
        return F.sum(axis=0), (np.cross(place, F) + M).sum(axis=0)

    def static(self, Q):
        """The static modal coordinates q = Q / omega^2 of the first len(Q) modes."""
        Q = np.asarray(Q, dtype=float)
        return Q/self.basis.omega[:len(Q)]**2


# ----- the structure in a flight (OF-0012 addendum 19) ------------------------------------------------------------------
def bridle_leg_forces(force, knot, attachments):
    """The tether's force on the wing, which the rigid model puts on the bridle point ``knot``, as the forces of the
    two bridle legs on their ``attachments`` [2, 3] (all in one set of axes): leg i pulls its attachment towards the
    knot with T_i >= 0, and T solves the knot's balance (the force lies in the plane of the two legs; what little does
    not is shared equally). Their sum is ``force`` and their moment about any point is that of ``force`` at the knot.
    A leg whose T comes out negative is slack: it takes nothing, the other takes the whole force.

    Returns (forces [2, 3], tensions [2], the part out of the legs' plane [N], slack: bool)."""
    force, knot = np.asarray(force, dtype=float).reshape(3), np.asarray(knot, dtype=float).reshape(3)
    attachments = np.asarray(attachments, dtype=float).reshape(2, 3)
    legs = knot - attachments
    lengths = np.linalg.norm(legs, axis=1)
    if np.any(lengths <= 0.0):
        raise ValueError("the bridle point lies on an attachment")
    directions = legs/lengths[:, None]
    tensions, *_ = np.linalg.lstsq(directions.T, force, rcond=None)
    slack = bool(np.any(tensions < 0.0))
    if slack:
        keep = int(np.argmax(tensions))
        forces = np.zeros((2, 3))
        forces[keep] = force
        kept = np.zeros(2)
        kept[keep] = float(np.linalg.norm(force))
        return forces, kept, 0.0, True
    rest = force - directions.T@tensions
    return tensions[:, None]*directions + 0.5*rest, tensions, float(np.linalg.norm(rest)), False


class FlexibleFlight:
    """The modal structure through a flight (addendum 19): a staggered coupling once a control period.

    ``begin()`` at the period's start (the nodes' displacement and rate from the modal state); ``surfaces(assembly)`` the
    period's deformed surfaces; ``elastic(rotation)(placed)`` the elastic velocity the solver adds to the rigid body's;
    ``aero_loads`` / ``carry_aero`` / ``no_aero`` what the aerodynamics give this period; ``rotor_loads``;
    ``tether_loads``; ``contact_loads`` (the perch); ``advance(angular velocity, dt)`` - Q held over the period, the
    closed-form step - returns the record's fields. The first period does not step: the structure is put at the static deflection of that period's
    loads, at rest (supplement 2). Everything in body axes (x aft, y to the right wing, z up).

    ``kinematics="second"`` with ``tree`` (addendum 21): the second-order kinematics of ``FlexibleSurfaces`` - the
    surfaces, the elastic velocity and every load's generalised force (the point loads then act where the structure
    carries them, their arms turned with the nodes)."""

    def __init__(self, basis, assembly, attachments, rotor_centres, rotor_axes, *, modes=None, stiffness_factor=1.0,
                 components=None, kinematics="linear", tree=None, rotor_moments=False):
        from ..structure.modal import ModalState
        count = basis.modes if modes is None else int(modes)
        used = basis.first(count)
        if stiffness_factor != 1.0:
            used = used.with_stiffness(float(stiffness_factor))
        self.basis = used
        self.flex = FlexibleSurfaces(used, assembly, components, tree=tree, kinematics=kinematics)
        self.state = ModalState(used)
        self.attachments = np.asarray(attachments, dtype=float).reshape(2, 3)          # port, starboard
        if not self.attachments[0, 1] < 0.0 < self.attachments[1, 1]:
            raise ValueError("the bridle attachments are (port, starboard): y < 0 and y > 0")
        self.attachment_nodes = (self.flex.node_of("wing_port", self.attachments[0]),
                                 self.flex.node_of("wing_starboard", self.attachments[1]))
        self.rotor_centres = np.asarray(rotor_centres, dtype=float).reshape(-1, 3)
        self.rotor_axes = np.asarray(rotor_axes, dtype=float).reshape(-1, 3)
        kinds = np.asarray(used.components).astype(str)
        rotors = np.flatnonzero(np.char.startswith(kinds, "rotor_assembly"))
        if not len(rotors):
            raise ValueError("the structure has no rotor assemblies")
        distance = np.linalg.norm(self.flex.nodes[rotors][None, :, :] - self.rotor_centres[:, None, :], axis=2)
        self.rotor_nodes = rotors[np.argmin(distance, axis=1)]
        self.rotor_node_distance_m = distance.min(axis=1)
        if np.any(self.rotor_node_distance_m > 1.0):
            raise ValueError(f"a rotor is {self.rotor_node_distance_m.max():.2f} m from the nearest rotor node of the structure")
        kinds_tip = [np.flatnonzero(kinds == name) for name in ("wing_port", "wing_starboard")]
        self.tip_nodes = tuple(int(rows[np.argmax(np.abs(self.flex.nodes[rows, 1]))]) for rows in kinds_tip)
        self.mip_node = int(used.index([used.meta["mip_node"]])[0]) if "mip_node" in used.meta else None
        zero = np.zeros_like(self.flex.nodes)
        self.u, self.theta, self.u_rate, self.theta_rate = zero, zero, zero, zero
        self.second_order_max_m = 0.0
        self.q_aero = np.zeros(used.modes)
        self.q_rotor = np.zeros(used.modes)
        self.q_tether = np.zeros(used.modes)
        self.q_contact = np.zeros(used.modes)
        self.with_rotor_moments = bool(rotor_moments)   # addendum 23: the rotors' moments too, when the flight gives them
        self.q_rotor_moment = np.zeros(used.modes)
        self._beam_rows = np.flatnonzero(~np.char.startswith(kinds, "rotor_assembly"))
        self._contact_nodes = {}
        self.aero_source = "none"
        self.leg_tensions = np.zeros(2)
        self.out_of_plane_N = 0.0
        self.slack = False
        self.counts = dict(solved=0, carried=0, none=0, slack_leg=0, periods=0)
        self.started = False                            # supplement 2: the first period sets the static deflection

    # ----- the period's start ---------------------------------------------------------------------------------------
    def begin(self):
        u, self.theta = self.flex.displacement(self.state.q)
        u_rate, theta_rate = self.flex.displacement(self.state.v)
        self.u = self.flex.total(u, self.theta)                        # linear: u itself
        self.u_rate = self.flex.total_rate(u_rate, self.theta, theta_rate)
        self.theta_rate = self.flex.spin(self.theta, theta_rate)       # the nodes' angular velocity
        self.second_order_max_m = float(np.linalg.norm(self.u - u, axis=1).max()) if self.flex.second else 0.0
        self.q_rotor = np.zeros(self.basis.modes)
        self.q_tether = np.zeros(self.basis.modes)
        self.q_contact = np.zeros(self.basis.modes)
        self.q_rotor_moment = np.zeros(self.basis.modes)
        self.leg_tensions, self.out_of_plane_N, self.slack = np.zeros(2), 0.0, False

    def surfaces(self, assembly):
        return self.flex.deformed(assembly, self.u, self.theta)

    def elastic(self, deformed, rotation):
        """For ``PlatformGroup.extra_loads(elastic=...)``: given the placed (inertial) surfaces it returns the function
        points -> elastic velocity (inertial); the points are the placed surfaces' load points or control points."""
        from ..aero.vsm import geometry
        rotation = np.asarray(rotation, dtype=float)
        at_load = self.flex.velocity(deformed, self.u, self.u_rate, self.theta_rate, 0.25)@rotation.T
        at_control = self.flex.velocity(deformed, self.u, self.u_rate, self.theta_rate, 0.75)@rotation.T

        def for_placed(placed):
            load_points, control_points = np.asarray(placed.cp), np.asarray(geometry(placed)[0])

            def velocity(points):
                points = np.asarray(points, dtype=float)
                if points.shape == load_points.shape and np.array_equal(points, load_points):
                    return at_load
                if points.shape == control_points.shape and np.array_equal(points, control_points):
                    return at_control
                raise ValueError("the elastic velocity is asked at points that are neither the surfaces' load points nor "
                                 "their control points")
            return velocity
        return for_placed

    # ----- the period's loads ---------------------------------------------------------------------------------------
    def aero_loads(self, deformed, panel_force, panel_couple=None):
        """The solved panel loads (body axes) on the deformed surfaces of this period."""
        F, M = self.flex.nodal_loads(deformed, self.u, panel_force, panel_couple)
        self.q_aero = self.flex.generalised_force(F, self.flex.modal_moments(F, M, self.theta))
        self.aero_source = "solved"

    def _carried(self, node, place, force):
        """Second order: Q of a force on the point the node carries (its arm turned with the node, the segments' term)."""
        F, M = self.flex.carried_point_load(node, place, self.theta, force)
        return self.flex.generalised_force(F, self.flex.modal_moments(F, M, self.theta))

    def carry_aero(self):
        """A period without solved panel loads in a flying mode: the last solved period's aerodynamic Q stays."""
        self.aero_source = "carried"

    def no_aero(self):
        """A period in which no distributed aerodynamic load is known (on the perch): none."""
        self.q_aero = np.zeros(self.basis.modes)
        self.aero_source = "none"

    def rotor_loads(self, thrusts):
        thrusts = np.asarray(thrusts, dtype=float)
        if thrusts.shape != (len(self.rotor_centres),):
            raise ValueError(f"one thrust a rotor ({len(self.rotor_centres)}) is needed")
        Q, rigid = np.zeros(self.basis.modes), np.zeros_like(self.u)       # the rotors' places are the rigid model's:
        for node, centre, axis, thrust in zip(self.rotor_nodes, self.rotor_centres, self.rotor_axes, thrusts):   # undeformed arms
            if self.flex.second:
                Q += self._carried(int(node), centre, thrust*axis)
            else:
                Q += self.flex.generalised_force(*self.flex.point_load(int(node), centre, rigid, thrust*axis))
        self.q_rotor = Q

    def rotor_moments(self, moments):
        """Addendum 23: each rotor's moment on the structure (body axes) - its aerodynamic torque about its axis, the
        gyroscopic moment and the reaction of its acceleration, as the rigid model takes them - a pure moment on the
        rotor's node."""
        moments = np.asarray(moments, dtype=float)
        if moments.shape != (len(self.rotor_centres), 3):
            raise ValueError(f"one moment a rotor ({len(self.rotor_centres)}) is needed")
        if not self.with_rotor_moments:
            raise ValueError("the structure was not asked to take the rotors' moments")
        Q, rigid, none = np.zeros(self.basis.modes), np.zeros_like(self.u), np.zeros(3)
        for node, centre, moment in zip(self.rotor_nodes, self.rotor_centres, moments):
            if self.flex.second:
                F, M = self.flex.carried_point_load(int(node), centre, self.theta, none, moment)
                Q += self.flex.generalised_force(F, self.flex.modal_moments(F, M, self.theta))
            else:
                Q += self.flex.generalised_force(*self.flex.point_load(int(node), centre, rigid, none, moment))
        self.q_rotor_moment = Q

    def tether_loads(self, force, knot):
        """The tether's end force on the wing and the bridle point (body axes) - through the two bridle legs."""
        forces, self.leg_tensions, self.out_of_plane_N, self.slack = bridle_leg_forces(force, knot, self.attachments)
        Q = np.zeros(self.basis.modes)
        for node, place, leg in zip(self.attachment_nodes, self.attachments, forces):
            if self.flex.second:
                Q += self._carried(node, place, leg)
            else:
                Q += self.flex.generalised_force(*self.flex.point_load(node, place, np.zeros_like(self.u), leg))
        self.q_tether = Q

    def contact_loads(self, places, forces):
        """The perch contactors' forces on the kite (body axes) at their places on it - each to the nearest beam node
        (supplement 1: on the perch they are what balances the tether's pull)."""
        Q, rigid = np.zeros(self.basis.modes), np.zeros_like(self.u)
        for place, force in zip(places, forces):
            key = tuple(float(v) for v in np.asarray(place, dtype=float))
            if key not in self._contact_nodes:
                distance = np.linalg.norm(self.flex.nodes[self._beam_rows] - np.asarray(key), axis=1)
                self._contact_nodes[key] = int(self._beam_rows[np.argmin(distance)])
            if np.any(force) and self.flex.second:
                Q += self._carried(self._contact_nodes[key], np.asarray(key), force)
            elif np.any(force):
                Q += self.flex.generalised_force(*self.flex.point_load(self._contact_nodes[key], np.asarray(key), rigid, force))
        self.q_contact = Q

    # ----- the period's end -----------------------------------------------------------------------------------------
    def advance(self, angular_velocity, dt):
        """Q held over ``dt``, the modal state advanced; the record's fields (of the period's start and its loads)."""
        centrifugal = self.basis.centrifugal_force(FLIP*np.asarray(angular_velocity, dtype=float))
        Q = self.q_aero + self.q_rotor + self.q_tether + self.q_contact + centrifugal
        if self.with_rotor_moments:                     # addendum 23
            Q = Q + self.q_rotor_moment
        before = self.state.energy().sum()
        q0 = self.state.q.copy()
        static_start = not self.started
        if static_start:                                # supplement 2: the structure starts at the static deflection of
            self.state.q = Q/self.basis.omega**2        # its first period's loads, at rest - not from zero with the loads
            self.state.v = np.zeros(self.basis.modes)   # put on at once
            self.state.time_s += float(dt)
            self.started = True
            work = 0.0
            before = self.state.energy().sum()
        else:
            self.state.step(Q, dt)
            work = float(Q@(self.state.q - q0))
        self.counts[self.aero_source] += 1
        self.counts["slack_leg"] += int(self.slack)
        self.counts["periods"] += 1
        twist = [float(self.theta[row, 1] - (0.0 if self.mip_node is None else self.theta[self.mip_node, 1])) for row in self.tip_nodes]
        second = {} if not self.flex.second else dict(
            flex_second_order_max_m=self.second_order_max_m,
            flex_tip_inboard_m=[float(-np.sign(self.flex.nodes[row, 1])*(self.u[row, 1])) for row in self.tip_nodes])
        return dict(second, flex_displacement_max_m=float(np.linalg.norm(self.u, axis=1).max()),
                    flex_rotation_max_rad=float(np.linalg.norm(self.theta, axis=1).max()),
                    flex_tip_up_m=[float(self.u[row, 2]) for row in self.tip_nodes], flex_tip_twist_rad=twist,
                    flex_q=[float(v) for v in q0[:6]], flex_energy_J=float(before),
                    flex_work_J=work, flex_dissipated_J=float(work - (self.state.energy().sum() - before)),
                    flex_aero=self.aero_source, flex_static_start=bool(static_start),
                    flex_leg_tension_N=[float(v) for v in self.leg_tensions],
                    flex_tether_out_of_plane_N=float(self.out_of_plane_N), flex_slack_leg=bool(self.slack),
                    flex_force_norms=dict(aero=float(np.linalg.norm(self.q_aero)), rotors=float(np.linalg.norm(self.q_rotor)),
                                          tether=float(np.linalg.norm(self.q_tether)), contacts=float(np.linalg.norm(self.q_contact)),
                                          centrifugal=float(np.linalg.norm(centrifugal)),
                                          **({} if not self.with_rotor_moments else
                                             dict(rotor_moments=float(np.linalg.norm(self.q_rotor_moment))))))

    def settings(self):
        if self.flex.second:
            model = ("OF-0012 addenda 19, 21: free-free modes in mean axes, a staggered coupling once a period; second-order "
                     "kinematics - an inextensible chain along the structure's tree and finite rotation of the edge points, "
                     "the velocity the geometry's derivative and the generalised forces its transpose (with the segments' "
                     "geometric-stiffness term); the modes' mass and stiffness stay linear")
        else:
            model = ("OF-0012 addendum 19: free-free modes in mean axes, a staggered coupling once a period; the surfaces "
                     "move linearly with the nodes (the lift change is wrong by the order of the rotation squared)")
        return dict({} if not self.flex.second else dict(kinematics="second"),
                    **({} if not self.with_rotor_moments else dict(rotor_moments=True)),
                    model=model,
                    modes=self.basis.modes, last_frequency_hz=float(self.basis.frequency_hz[-1]),
                    stiffness_factor=self.basis.meta.get("stiffness_factor", 1.0), damping=self.basis.meta.get("damping"),
                    structure=self.basis.meta.get("structure"), model_file_sha256=self.basis.meta.get("model_file_sha256"),
                    attachment_nodes=[int(self.basis.labels[n]) for n in self.attachment_nodes],
                    rotor_nodes=[int(self.basis.labels[n]) for n in self.rotor_nodes],
                    rotor_node_distance_m=[float(v) for v in self.rotor_node_distance_m],
                    not_in_the_generalised_forces=("the rotors' torques and gyroscopic moments, the blown-wing term, the "
                                                   "fuselage's and the parasitic drag; no aerodynamic term in table periods")
                    if not self.with_rotor_moments else
                    ("the blown-wing term, the fuselage's and the parasitic drag, the rotors' in-plane forces; no aerodynamic "
                     "term in table periods"))
