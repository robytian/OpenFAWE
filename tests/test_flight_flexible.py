"""OF-0012 addendum 18 (aeroelastic step 3): ``openfawe.flight.flexible`` - the surfaces tied to the structure's nodes.
A made-up structure whose "modes" are rigid-body fields (so every answer is known in closed form), and the M600's real
modal file with its real surfaces (B5-A1, B5-A2 with made-up panel loads; the aerodynamic checks are ``b5a.py``'s)."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from openfawe.aero.aircraft import WingAssembly  # noqa: E402
from openfawe.aero.wing import Wing  # noqa: E402
from openfawe.flight import flexible as FX  # noqa: E402
from openfawe.structure.modal import ModalBasis  # noqa: E402

MODES_FILE = ROOT/"cases/structure/m600_modes_n4.npz"


ROTORS_BODY = np.array([[-1.0, -2.0, 0.8], [-1.0, -2.0, -0.9], [-1.0, 2.0, 0.8], [-1.0, 2.0, -0.9]])   # body axes


def rigid_basis(a, b, rotors=False, zeta=0.05, centrifugal=None):
    """A structure of two wing halves and a tail (and, asked for, four rotor assemblies) whose modes are the rigid fields
    u = a_i + b_i x r, theta = b_i - in the structure's axes, which the made-up vectors are given in."""
    a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    y = np.linspace(0.25, 3.75, 8)
    positions = np.concatenate([np.column_stack([np.zeros(8), -y[::-1], np.zeros(8)]),
                                np.column_stack([np.zeros(8), y, np.zeros(8)]),
                                np.array([[-5.0, 0.0, -0.2], [-5.0, 0.0, -1.2]])])
    components = ["wing_port"]*8 + ["wing_starboard"]*8 + ["vertical_stabilizer"]*2
    if rotors:
        positions = np.concatenate([positions, ROTORS_BODY*FX.FLIP + [0.05, 0.0, 0.0]])    # a little off the discs
        components += [f"rotor_assembly_{k}" for k in range(len(ROTORS_BODY))]
    translation = a[:, None, :] + np.cross(b[:, None, :], positions[None, :, :])
    rotation = np.repeat(b[:, None, :], len(positions), axis=1)
    modes = len(a)
    return ModalBasis(np.arange(1.0, modes + 1.0), translation, rotation, np.arange(100, 100 + len(positions)), positions,
                      np.array(components), np.zeros((modes, 3, 3)) if centrifugal is None else np.asarray(centrifugal, float),
                      np.full(modes, float(zeta)), dict(made_up=True, mip_node=107))


def surfaces():
    """A wing of 8 panels and a fin of 2, body axes (x aft, y right, z up)."""
    y = np.linspace(-4.0, 4.0, 9)
    le = np.column_stack([-0.3 + 0.02*np.abs(y), y, 0.05*np.abs(y)])
    te = le + [1.2, 0.0, 0.0]
    te[:, 1] *= 0.8                                        # tapered in plan: a trailing-edge point has another nearest node
    wing = Wing(le, te)
    z = np.linspace(0.0, 1.5, 3)
    fin_le = np.column_stack([4.6 + 0.2*z, np.zeros(3), z])
    fin = Wing(fin_le, fin_le + [0.9, 0.0, 0.0])
    return WingAssembly((wing, fin), ("Wing", "Vertical tail"))


class RigidModes(unittest.TestCase):
    """With rigid-body fields for modes every map has a closed form."""

    A = np.array([[0.3, -0.2, 0.5], [0.0, 0.1, -0.4]])
    B = np.array([[0.02, -0.05, 0.03], [-0.04, 0.01, 0.06]])

    def setUp(self):
        self.assembly = surfaces()
        self.flex = FX.FlexibleSurfaces(rigid_basis(self.A, self.B), self.assembly)
        self.a, self.b = self.A*FX.FLIP, self.B*FX.FLIP                       # the same fields in body axes
        rng = np.random.default_rng(3)
        self.force = rng.normal(size=(self.assembly.panels, 3))*100.0
        self.couple = rng.normal(size=(self.assembly.panels, 3))*10.0

    def test_owners_by_component_and_side(self):
        kinds = np.asarray(self.flex.basis.components)
        wing = self.assembly.wings[0]
        for point, owner in zip(wing.leading_edge, self.flex.le_owner[0]):
            self.assertEqual(kinds[owner], "wing_starboard" if point[1] >= 0.0 else "wing_port")
        self.assertTrue(all(kinds[o] == "vertical_stabilizer" for o in self.flex.te_owner[1]))
        for point, owner in zip(wing.trailing_edge, self.flex.te_owner[0]):     # the nearest of its own component
            rows = np.flatnonzero(kinds == kinds[owner])
            self.assertAlmostEqual(np.linalg.norm(self.flex.nodes[owner] - point),
                                   np.linalg.norm(self.flex.nodes[rows] - point, axis=1).min())
        self.assertEqual(self.flex.corner_owner.shape, (self.assembly.panels, 4))
        n = wing.panels                                                        # LE_j, TE_j, LE_j+1, TE_j+1 of each panel
        np.testing.assert_array_equal(self.flex.corner_owner[:n], np.column_stack([
            self.flex.le_owner[0][:-1], self.flex.te_owner[0][:-1], self.flex.le_owner[0][1:], self.flex.te_owner[0][1:]]))
        np.testing.assert_array_equal(self.flex.corner_owner[n:, 0], self.flex.le_owner[1][:-1])

    def test_the_panels_points_are_the_wing_s_own(self):
        from openfawe.aero.vsm import geometry
        np.testing.assert_allclose(self.flex.points(self.assembly), self.assembly.cp, rtol=0, atol=1e-14)        # 1/4 chord
        np.testing.assert_allclose(self.flex.points(self.assembly, 0.75), geometry(self.assembly)[0], rtol=0, atol=1e-14)
        corners, fractions = self.flex.corners(self.assembly)
        self.assertEqual(corners.shape, (self.assembly.panels, 4, 3))
        self.assertTrue(np.all((fractions > 0.0) & (fractions < 1.0)))
        np.testing.assert_allclose(self.flex.weights(fractions, 0.25).sum(axis=1), 1.0, atol=1e-15)

    def test_the_velocity_is_the_geometry_s_own_motion(self):
        """Any nodal field (not a mode's): the load points and the control points of the deformed surfaces move as the
        velocity map says - up to a slide along the bound line (``Wing`` places its load points anew on a stretched
        line), which the combination of the four corners does not have."""
        from openfawe.aero.vsm import geometry
        rng = np.random.default_rng(8)
        u, theta = rng.normal(size=self.flex.nodes.shape)*0.1, rng.normal(size=self.flex.nodes.shape)*0.05
        zero = np.zeros_like(u)
        eps = 1e-6
        moved = self.flex.deformed(self.assembly, eps*u, eps*theta)
        corners, fractions = self.flex.corners(self.assembly)
        corners_moved, _ = self.flex.corners(moved)
        along = np.concatenate([w.dl/np.linalg.norm(w.dl, axis=1)[:, None] for w in self.assembly.wings])
        for fraction, before, after in ((0.25, self.assembly.cp, moved.cp), (0.75, geometry(self.assembly)[0], geometry(moved)[0])):
            field = self.flex.velocity(self.assembly, zero, u, theta, fraction)
            fixed = np.einsum("jc,jcx->jx", self.flex.weights(fractions, fraction), corners_moved)   # the same weights
            np.testing.assert_allclose((fixed - before)/eps, field, rtol=0, atol=1e-8)
            if fraction == 0.25:                           # Wing's own load point: the same, but for the slide along the
                slide = (after - before)/eps - field       # bound line
                self.assertLess(np.abs(np.cross(slide, along)).max(), 1e-5)
                self.assertGreater(np.abs(slide).max(), 1e-3)                                       # (and it is there)

    def test_the_deformed_surfaces_follow_the_rigid_field(self):
        q = np.array([0.7, -1.3])
        u, theta = self.flex.displacement(q)
        a, b = q@self.a, q@self.b
        np.testing.assert_allclose(u, a + np.cross(b, self.flex.nodes), atol=1e-14)
        np.testing.assert_allclose(theta, np.broadcast_to(b, theta.shape), atol=1e-15)
        moved = self.flex.deformed(self.assembly, u, theta)
        for before, after in zip(self.assembly.wings, moved.wings):
            for name in ("leading_edge", "trailing_edge"):                     # p' = p + a + b x p, whoever the owner is
                p = getattr(before, name)
                np.testing.assert_allclose(getattr(after, name), p + a + np.cross(b, p), atol=1e-13)
        u_rel, theta_rel = self.flex.relative(u, theta, 5)                     # a rigid field seen from one of its nodes
        np.testing.assert_allclose(u_rel, 0.0, atol=1e-13)
        np.testing.assert_allclose(theta_rel, 0.0, atol=1e-15)

    def test_every_edge_point_moves_with_its_own_node(self):
        rng = np.random.default_rng(5)                                         # any nodal field, not a mode's
        u, theta = rng.normal(size=self.flex.nodes.shape)*0.1, rng.normal(size=self.flex.nodes.shape)*0.05
        moved = self.flex.deformed(self.assembly, u, theta)
        for before, after, le_owner, te_owner in zip(self.assembly.wings, moved.wings, self.flex.le_owner, self.flex.te_owner):
            for name, owner in (("leading_edge", le_owner), ("trailing_edge", te_owner)):
                p = getattr(before, name)
                np.testing.assert_allclose(getattr(after, name), p + u[owner] + np.cross(theta[owner], p - self.flex.nodes[owner]),
                                           atol=1e-14)
        self.assertFalse(np.array_equal(self.flex.le_owner[0], self.flex.te_owner[0]))    # so the two are told apart

    def test_zero_is_nothing(self):                                            # B5-A2
        zero = np.zeros_like(self.flex.nodes)
        same = self.flex.deformed(self.assembly, zero, zero)
        for before, after in zip(self.assembly.wings, same.wings):
            for name in ("leading_edge", "trailing_edge", "cp", "area"):
                self.assertTrue(np.array_equal(getattr(before, name), getattr(after, name)), name)
        np.testing.assert_array_equal(self.flex.velocity(self.assembly, zero, zero, zero), 0.0)
        q = np.array([0.4, 0.2])
        u, theta = self.flex.displacement(q)
        np.testing.assert_array_equal(self.flex.velocity(self.flex.deformed(self.assembly, u, theta), u, zero, zero), 0.0)

    def test_velocity_of_a_rigid_field(self):
        from openfawe.aero.vsm import geometry
        rate = np.array([1.5, -0.5])
        u_rate, theta_rate = self.flex.displacement(rate)
        zero = np.zeros_like(u_rate)
        a, b = rate@self.a, rate@self.b
        for fraction, points in ((0.25, self.assembly.cp), (0.75, geometry(self.assembly)[0])):   # load and control points
            np.testing.assert_allclose(self.flex.velocity(self.assembly, zero, u_rate, theta_rate, fraction),
                                       a + np.cross(b, points), atol=1e-13)
        # at a displaced state the arms are about the moved nodes: each corner has a' + b' x (corner - u of its node)
        u, theta = self.flex.displacement(np.array([0.9, 0.6]))
        moved = self.flex.deformed(self.assembly, u, theta)
        corners, fractions = self.flex.corners(moved)
        each = a + np.cross(b, corners - u[self.flex.corner_owner])
        np.testing.assert_allclose(self.flex.velocity(moved, u, u_rate, theta_rate),
                                   np.einsum("jc,jcx->jx", self.flex.weights(fractions, 0.25), each), atol=1e-13)
        with self.assertRaises(ValueError):
            self.flex.velocity(WingAssembly(self.assembly.wings[:1], ("Wing",)), zero, u_rate, theta_rate)

    def virtual_work(self, flex, moved, u, force, couple, modes):
        """The panels' own virtual work written out: every corner's share on its node's rigid field."""
        corners, fractions = flex.corners(moved)
        weights = flex.weights(fractions, 0.25)
        owner = flex.corner_owner
        arms = corners - (flex.nodes[owner] + u[owner])
        out = []
        for i in range(modes):
            field = flex.shape_u[i][owner] + np.cross(flex.shape_r[i][owner], arms)             # [panels, 4, 3]
            out.append(np.sum(weights[:, :, None]*field*force[:, None, :])
                       + np.sum(weights[:, :, None]*flex.shape_r[i][owner]*couple[:, None, :]))
        return np.array(out)

    def test_loads_keep_their_resultant_and_do_the_rigid_work(self):
        for q in (np.zeros(2), np.array([0.5, -0.8])):
            u, theta = self.flex.displacement(q)
            moved = self.flex.deformed(self.assembly, u, theta)
            F, M = self.flex.nodal_loads(moved, u, self.force, self.couple)
            total_f, total_m = self.flex.totals(F, M, u)
            np.testing.assert_allclose(total_f, self.force.sum(axis=0), rtol=0, atol=1e-10)
            np.testing.assert_allclose(total_m, (np.cross(moved.cp, self.force) + self.couple).sum(axis=0), rtol=0, atol=1e-9)
            Q = self.flex.generalised_force(F, M)
            np.testing.assert_allclose(Q, self.flex.basis.generalised_force(F*FX.FLIP, M*FX.FLIP), rtol=1e-13, atol=1e-10)
            # the work of the resultant on a rigid field: a.F + b.(M about the origin) - b.sum(u x F) (the arms are
            # about the moved nodes)
            want = self.a@total_f + self.b@(total_m - np.cross(u, F).sum(axis=0))
            np.testing.assert_allclose(Q, want, rtol=1e-12, atol=1e-9)
            np.testing.assert_allclose(Q, self.virtual_work(self.flex, moved, u, self.force, self.couple, 2), rtol=1e-12, atol=1e-9)
        self.assertEqual(self.flex.generalised_force(F, M, modes=1).shape, (1,))

    def test_the_loads_are_the_transpose_of_the_velocity(self):
        """Power: the panels' forces on the load points' elastic velocity equal the nodal loads on the nodes' rates
        (the couples aside), for any nodal rates."""
        rng = np.random.default_rng(21)
        u, theta = self.flex.displacement(np.array([0.3, 0.4]))
        moved = self.flex.deformed(self.assembly, u, theta)
        u_rate, theta_rate = rng.normal(size=u.shape), rng.normal(size=u.shape)
        F, M = self.flex.nodal_loads(moved, u, self.force)
        power = np.sum(self.force*self.flex.velocity(moved, u, u_rate, theta_rate))
        self.assertAlmostEqual(power, np.sum(F*u_rate) + np.sum(M*theta_rate), delta=1e-9*abs(power))
        with self.assertRaises(ValueError):
            self.flex.nodal_loads(moved, u, self.force, self.couple[:-1])

    def test_a_point_load(self):
        zero = np.zeros_like(self.flex.nodes)
        node = self.flex.node_of("vertical_stabilizer", [5.0, 0.0, 1.0])
        self.assertEqual(str(self.flex.basis.components[node]), "vertical_stabilizer")
        position, force, moment = np.array([5.2, 0.1, 0.9]), np.array([10.0, -20.0, 30.0]), np.array([1.0, 2.0, -3.0])
        F, M = self.flex.point_load(node, position, zero, force, moment)
        np.testing.assert_allclose(self.flex.generalised_force(F, M), self.a@force + self.b@(np.cross(position, force) + moment),
                                   rtol=1e-12)
        self.assertEqual(np.count_nonzero(np.abs(F).sum(axis=1)), 1)
        with self.assertRaises(ValueError):
            self.flex.node_of("fuselage", position)

    def test_static_coordinates(self):
        np.testing.assert_allclose(self.flex.static([4.0, 9.0]), np.array([4.0, 9.0])/(2*np.pi*np.array([1.0, 2.0]))**2)

    def test_refusals(self):
        basis = rigid_basis(self.A, self.B)
        with self.assertRaisesRegex(ValueError, "no structural component is given"):
            FX.FlexibleSurfaces(basis, self.assembly, components={"Wing": ("wing_port", "wing_starboard")})
        with self.assertRaisesRegex(ValueError, "has no component"):
            FX.FlexibleSurfaces(basis, self.assembly, components={"Wing": ("wing_port", "wing_starboard"), "Vertical tail": "fin"})
        with self.assertRaisesRegex(ValueError, "from the nearest node"):
            FX.FlexibleSurfaces(basis, self.assembly, max_distance_m=0.5)
        other = WingAssembly(self.assembly.wings[:1], ("Wing",))
        zero = np.zeros_like(self.flex.nodes)
        with self.assertRaisesRegex(ValueError, "not the surfaces"):
            self.flex.deformed(other, zero, zero)
        with self.assertRaises(ValueError):
            self.flex.displacement(np.zeros(3))
        with self.assertRaises(ValueError):
            self.flex.nodal_loads(self.assembly, zero, self.force[:-1])


class BridleLegs(unittest.TestCase):
    """Addendum 19: the tether's force at the bridle point as the two legs' forces on their attachments."""

    PORT, STARBOARD = np.array([0.15, -5.9, -0.13]), np.array([0.15, 5.9, -0.13])

    def knot(self, swing=0.3, offset=0.0, radius=4.8):
        pivot = 0.5*(self.PORT + self.STARBOARD) + [0.0, offset, 0.0]
        return pivot + radius*np.array([np.sin(swing), 0.0, -np.cos(swing)])

    def test_resultant_and_moment_are_the_one_force_s(self):
        attachments = np.array([self.PORT, self.STARBOARD])
        rng = np.random.default_rng(4)
        for swing, offset in ((0.0, 0.0), (0.4, -0.5), (-0.7, 0.3)):
            knot = self.knot(swing, offset)
            for _ in range(5):                                         # a force in the legs' plane, both legs pulling
                tensions = rng.uniform(1e3, 1e5, size=2)
                directions = (knot - attachments)/np.linalg.norm(knot - attachments, axis=1)[:, None]
                force = tensions@directions
                forces, found, rest, slack = FX.bridle_leg_forces(force, knot, attachments)
                self.assertFalse(slack)
                np.testing.assert_allclose(found, tensions, rtol=1e-11)
                self.assertLess(rest, 1e-9*np.linalg.norm(force))
                np.testing.assert_allclose(forces.sum(axis=0), force, rtol=0, atol=1e-9*np.linalg.norm(force))
                moment = np.cross(attachments, forces).sum(axis=0)
                np.testing.assert_allclose(moment, np.cross(knot, force), rtol=0, atol=1e-9*np.linalg.norm(np.cross(knot, force)))

    def test_a_force_along_the_middle_pulls_both_legs_alike(self):
        knot = self.knot(0.2)
        pivot = 0.5*(self.PORT + self.STARBOARD)
        force = 5e4*(knot - pivot)/np.linalg.norm(knot - pivot)
        forces, tensions, rest, slack = FX.bridle_leg_forces(force, knot, [self.PORT, self.STARBOARD])
        self.assertAlmostEqual(tensions[0], tensions[1], delta=1e-9*tensions[0])
        self.assertGreater(tensions[0], 0.5*5e4)                       # two legs at an angle carry more than half each
        self.assertFalse(slack)

    def test_a_part_out_of_the_plane_is_shared_and_the_sum_kept(self):
        knot = self.knot(0.0)
        normal = np.cross(knot - self.PORT, knot - self.STARBOARD)
        force = np.array([0.0, 0.0, -4e4]) + 300.0*normal/np.linalg.norm(normal)
        forces, tensions, rest, slack = FX.bridle_leg_forces(force, knot, [self.PORT, self.STARBOARD])
        self.assertAlmostEqual(rest, 300.0, delta=1e-6)
        np.testing.assert_allclose(forces.sum(axis=0), force, atol=1e-8)

    def test_a_slack_leg_takes_nothing(self):
        knot = self.knot(0.0)
        force = 2e4*(knot - self.STARBOARD)/np.linalg.norm(knot - self.STARBOARD) - 3e3*(knot - self.PORT)/np.linalg.norm(knot - self.PORT)
        forces, tensions, rest, slack = FX.bridle_leg_forces(force, knot, [self.PORT, self.STARBOARD])
        self.assertTrue(slack)
        np.testing.assert_array_equal(forces[0], 0.0)
        np.testing.assert_allclose(forces[1], force)
        self.assertEqual(tensions[0], 0.0)
        zero = FX.bridle_leg_forces(np.zeros(3), knot, [self.PORT, self.STARBOARD])       # no force: nothing, not slack
        self.assertEqual((float(np.abs(zero[0]).max()), zero[3]), (0.0, False))
        with self.assertRaises(ValueError):
            FX.bridle_leg_forces(force, self.PORT, [self.PORT, self.STARBOARD])


class Flight(unittest.TestCase):
    """Addendum 19, B5-U: the structure through a period, on the made-up structure whose modes are rigid fields."""

    A = np.array([[0.3, -0.2, 0.5], [0.0, 0.1, -0.4]])
    B = np.array([[0.02, -0.05, 0.03], [-0.04, 0.01, 0.06]])
    ATTACH = np.array([[0.15, -3.2, -0.1], [0.15, 3.2, -0.1]])
    AXES = np.array([[-1.0, 0.0, 0.0]]*4)

    def flight(self, zeta=0.05, centrifugal=None, **kw):
        self.assembly = surfaces()
        self.a, self.b = self.A*FX.FLIP, self.B*FX.FLIP
        return FX.FlexibleFlight(rigid_basis(self.A, self.B, rotors=True, zeta=zeta, centrifugal=centrifugal), self.assembly,
                                 self.ATTACH, ROTORS_BODY, self.AXES, **kw)

    def test_the_loads_work_on_rigid_fields(self):
        flight = self.flight()
        flight.begin()
        thrusts = np.array([900.0, -400.0, 1200.0, 300.0])
        flight.rotor_loads(thrusts)
        force = (thrusts[:, None]*self.AXES).sum(axis=0)
        moment = np.cross(ROTORS_BODY, thrusts[:, None]*self.AXES).sum(axis=0)
        np.testing.assert_allclose(flight.q_rotor, self.a@force + self.b@moment, rtol=1e-12)
        self.assertLess(flight.rotor_node_distance_m.max(), 0.06)
        knot = np.array([0.4, -0.3, -4.5])
        pull = 3e4*(np.array([2.0, 1.0, -9.0])/np.linalg.norm([2.0, 1.0, -9.0]))
        pull -= (pull@np.cross(knot - self.ATTACH[0], knot - self.ATTACH[1]))*np.cross(knot - self.ATTACH[0], knot - self.ATTACH[1]) \
            / np.linalg.norm(np.cross(knot - self.ATTACH[0], knot - self.ATTACH[1]))**2          # into the legs' plane
        flight.tether_loads(pull, knot)
        np.testing.assert_allclose(flight.q_tether, self.a@pull + self.b@np.cross(knot, pull), rtol=1e-10)
        self.assertFalse(flight.slack)
        self.assertTrue(np.all(flight.leg_tensions > 0.0))
        with self.assertRaises(ValueError):
            flight.rotor_loads(thrusts[:3])

    def test_a_period_is_the_closed_form_step(self):
        """Aerodynamic, rotor and tether loads and the centrifugal term (made-up matrices, the body's rate in body axes
        turned into the structure's) all in Q; the state is ``modal.advance`` of that Q."""
        from openfawe.structure import modal as MD
        rng = np.random.default_rng(13)
        matrices = rng.normal(size=(2, 3, 3))*40.0
        flight = self.flight(centrifugal=matrices)
        force, couple = rng.normal(size=(self.assembly.panels, 3))*50.0, rng.normal(size=(self.assembly.panels, 3))*5.0
        thrusts = np.array([900.0, -400.0, 1200.0, 300.0])
        knot, pull = np.array([0.4, -0.3, -4.5]), np.array([300.0, 150.0, -4000.0])
        q, v = np.zeros(2), np.zeros(2)
        omega_body = np.array([0.1, -0.3, 0.2])
        w = FX.FLIP*omega_body                                                 # the structure's axes
        centrifugal = np.array([np.trace(B)*(w@w) - w@B@w for B in matrices])
        self.assertGreater(np.abs(centrifugal - np.array([np.trace(B)*(omega_body@omega_body) - omega_body@B@omega_body
                                                          for B in matrices])).max(), 1.0)      # the flip matters here
        legs = FX.bridle_leg_forces(pull, knot, self.ATTACH)[0]
        places = np.array([[0.02, -1.3, -0.85], [0.02, 1.1, -0.85], [3.0, -0.2, -0.5], ROTORS_BODY[0]])   # perch contactors
        pushes = np.array([[10.0, 0.0, 2500.0], [0.0, 0.0, 0.0], [-40.0, 30.0, 900.0], [0.0, 0.0, 50.0]])  # (the second one
                                                                               # open; the last sits on a rotor's place)
        for k in range(5):
            flight.begin()
            np.testing.assert_allclose(flight.u, flight.flex.displacement(q)[0], atol=1e-15)
            deformed = flight.surfaces(self.assembly)
            flight.aero_loads(deformed, force, couple)
            flight.rotor_loads(thrusts)
            flight.tether_loads(pull, knot)
            flight.contact_loads(places, pushes)
            Q = (flight.flex.generalised_force(*flight.flex.nodal_loads(deformed, flight.u, force, couple))
                 + self.a@(thrusts[:, None]*self.AXES).sum(axis=0) + self.b@np.cross(ROTORS_BODY, thrusts[:, None]*self.AXES).sum(axis=0)
                 + self.a@legs.sum(axis=0) + self.b@np.cross(self.ATTACH, legs).sum(axis=0)
                 + self.a@pushes.sum(axis=0) + self.b@np.cross(places, pushes).sum(axis=0) + centrifugal)
            fields = flight.advance(omega_body, 0.01)
            if k == 0:                                                         # the first period: the static deflection of
                q, v = Q/flight.basis.omega**2, np.zeros(2)                    # its loads, at rest (supplement 2)
                self.assertTrue(fields["flex_static_start"])
                self.assertEqual((fields["flex_work_J"], fields["flex_dissipated_J"]), (0.0, 0.0))
            else:
                q, v = MD.advance(q, v, Q, flight.basis.omega, flight.basis.zeta, 0.01)
                self.assertFalse(fields["flex_static_start"])
            np.testing.assert_allclose(flight.state.q, q, rtol=1e-12, atol=1e-18)
            np.testing.assert_allclose(flight.state.v, v, rtol=1e-12, atol=1e-18)
            self.assertEqual((fields["flex_aero"], fields["flex_slack_leg"], len(fields["flex_q"])), ("solved", False, 2))
            self.assertAlmostEqual(fields["flex_force_norms"]["centrifugal"], float(np.linalg.norm(centrifugal)), delta=1e-9)
            self.assertGreater(fields["flex_force_norms"]["contacts"], 0.0)
            self.assertGreaterEqual(fields["flex_dissipated_J"], -1e-12*abs(fields["flex_work_J"]))
        self.assertEqual(flight.counts, dict(solved=5, carried=0, none=0, slack_leg=0, periods=5))
        self.assertGreater(fields["flex_displacement_max_m"], 0.0)
        kinds = np.asarray(flight.basis.components).astype(str)                # never a rotor's node, and found once
        self.assertEqual(len(flight._contact_nodes), 4)                        # one node a place, the open one's too
        self.assertFalse(any(kinds[n].startswith("rotor") for n in flight._contact_nodes.values()))
        flight.begin()                                                         # a new period starts with none of them
        self.assertEqual(float(np.abs(flight.q_contact).max()), 0.0)

    def test_the_power_account(self):
        """Every period Q.dq - dE >= 0 (the damping's dissipation); nothing is lost without damping."""
        for zeta, exact in ((0.0, True), (0.05, False), (1.5, False)):
            flight = self.flight(zeta=zeta)
            rng = np.random.default_rng(7)
            dissipated = []
            for k in range(60):
                flight.begin()
                flight.q_aero = rng.normal(size=2)*100.0
                flight.aero_source = "solved"
                dissipated.append(flight.advance(np.zeros(3), 0.01)["flex_dissipated_J"])
            scale = flight.state.energy().sum()
            if exact:
                self.assertLess(np.abs(dissipated).max(), 1e-9*scale)
            else:
                self.assertGreaterEqual(min(dissipated), -1e-12*scale)
                self.assertGreater(sum(dissipated), 1e-3*scale)

    def test_table_and_carried_periods(self):
        flight = self.flight()
        flight.begin()
        flight.aero_loads(self.assembly, np.ones((self.assembly.panels, 3)))
        kept = flight.q_aero.copy()
        flight.advance(np.zeros(3), 0.01)
        flight.begin()
        flight.carry_aero()
        self.assertEqual(flight.advance(np.zeros(3), 0.01)["flex_aero"], "carried")
        np.testing.assert_array_equal(flight.q_aero, kept)
        flight.begin()
        flight.no_aero()
        fields = flight.advance(np.zeros(3), 0.01)
        self.assertEqual((fields["flex_aero"], float(np.abs(flight.q_aero).max())), ("none", 0.0))
        self.assertEqual(flight.counts, dict(solved=1, carried=1, none=1, slack_leg=0, periods=3))

    def test_the_elastic_velocity_for_the_solver(self):
        from openfawe.aero.vsm import geometry
        flight = self.flight()
        flight.state.q[:] = [0.02, -0.01]
        flight.state.v[:] = [1.5, -0.5]
        flight.begin()
        deformed = flight.surfaces(self.assembly)
        angle = 0.4
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
        placed = deformed.transformed(rotation, np.array([10.0, -3.0, 50.0]))
        velocity = flight.elastic(deformed, rotation)(placed)
        a, b = flight.state.v@self.a, flight.state.v@self.b                    # the rate's rigid field, body axes
        corners, fractions = flight.flex.corners(deformed)
        for fraction, points in ((0.25, placed.cp), (0.75, geometry(placed)[0])):
            each = a + np.cross(b, corners - flight.u[flight.flex.corner_owner])
            want = np.einsum("jc,jcx->jx", flight.flex.weights(fractions, fraction), each)@rotation.T
            np.testing.assert_allclose(velocity(points.copy()), want, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "neither the surfaces' load points"):
            velocity(placed.cp + 1e-6)
        with self.assertRaises(ValueError):
            velocity(placed.cp[:-1])
        still = self.flight()                                                  # nothing moving: zero, and exactly
        still.begin()
        np.testing.assert_array_equal(still.elastic(self.assembly, rotation)(self.assembly.transformed(rotation, np.zeros(3)))(
            self.assembly.transformed(rotation, np.zeros(3)).cp), 0.0)

    def test_stiffness_and_the_number_of_modes(self):
        one = self.flight(modes=1)
        self.assertEqual((one.basis.modes, one.state.q.shape), (1, (1,)))
        stiff = self.flight(stiffness_factor=1e4)
        np.testing.assert_allclose(stiff.basis.omega, 100.0*self.flight().basis.omega)
        self.assertEqual(stiff.settings()["stiffness_factor"], 1e4)
        with self.assertRaisesRegex(ValueError, "port, starboard"):
            FX.FlexibleFlight(rigid_basis(self.A, self.B, rotors=True), surfaces(), self.ATTACH[::-1], ROTORS_BODY, self.AXES)
        with self.assertRaisesRegex(ValueError, "no rotor assemblies"):
            FX.FlexibleFlight(rigid_basis(self.A, self.B), surfaces(), self.ATTACH, ROTORS_BODY, self.AXES)
        with self.assertRaisesRegex(ValueError, "from the nearest rotor node"):
            FX.FlexibleFlight(rigid_basis(self.A, self.B, rotors=True), surfaces(), self.ATTACH, ROTORS_BODY + [0.0, 0.0, 3.0], self.AXES)


@unittest.skipUnless(MODES_FILE.exists(), "the M600's modal file is not here")
class M600(unittest.TestCase):
    """The real structure and the real surfaces; made-up panel loads (B5-A1 and B5-A2 without an aerodynamic solve)."""

    @classmethod
    def setUpClass(cls):
        from openfawe.flight.platform_surfaces import default_p1
        cls.basis = ModalBasis.load(MODES_FILE)
        cls.p1 = default_p1(ROOT)
        cls.flex = FX.FlexibleSurfaces(cls.basis, cls.p1.assembly)

    def test_every_point_is_near_its_node(self):
        kinds = np.asarray(self.basis.components).astype(str)
        assembly = self.p1.assembly
        self.assertEqual(set(assembly.names), set(FX.M600_SURFACE_COMPONENTS))
        worst = 0.0
        for name, wing, le_owner in zip(assembly.names, assembly.wings, self.flex.le_owner):
            worst = max(worst, np.linalg.norm(wing.leading_edge - self.flex.nodes[le_owner], axis=1).max())
            for point, owner in zip(wing.leading_edge, le_owner):
                self.assertEqual(kinds[owner], self.flex.component_of(name, point[1]))
        self.assertLess(worst, 1.6)                       # a leading edge is within a chord and a node spacing of its beam
        used = {kinds[o] for o in self.flex.corner_owner.ravel()}
        self.assertEqual(used, {"wing_port", "wing_starboard", "horizontal_stabilizer_port", "horizontal_stabilizer_starboard",
                                "vertical_stabilizer", "pylon_port_1", "pylon_port_2", "pylon_starboard_1", "pylon_starboard_2"})

    def test_transfer_and_virtual_work(self):             # B5-A1 with made-up loads, at zero and at a deformed state
        rng = np.random.default_rng(11)
        panels = self.p1.assembly.panels
        force, couple = rng.normal(size=(panels, 3))*1000.0, rng.normal(size=(panels, 3))*100.0
        period = self.p1.period(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0]))       # the elevator turned too
        for assembly in (self.p1.assembly, period.assembly):
            np.testing.assert_allclose(self.flex.points(assembly), assembly.cp, rtol=0, atol=1e-13)
            for q in (np.zeros(self.basis.modes), rng.normal(size=self.basis.modes)*0.02):
                u, theta = self.flex.displacement(q)
                moved = self.flex.deformed(assembly, u, theta)
                F, M = self.flex.nodal_loads(moved, u, force, couple)
                total_f, total_m = self.flex.totals(F, M, u)
                want_f, want_m = force.sum(axis=0), (np.cross(moved.cp, force) + couple).sum(axis=0)
                self.assertLessEqual(np.abs(total_f - want_f).max()/np.abs(want_f).max(), 1e-12)
                self.assertLessEqual(np.abs(total_m - want_m).max()/np.abs(want_m).max(), 1e-12)
                Q = self.flex.generalised_force(F, M)
                direct = RigidModes.virtual_work(None, self.flex, moved, u, force, couple, self.basis.modes)
                through_the_basis = self.basis.generalised_force(F*FX.FLIP, M*FX.FLIP)
                self.assertLessEqual(np.abs(Q - direct).max()/np.abs(Q).max(), 1e-12)
                self.assertLessEqual(np.abs(Q - through_the_basis).max()/np.abs(Q).max(), 1e-12)

    def test_zero_is_the_period_s_own_surfaces(self):     # B5-A2
        zero = np.zeros_like(self.flex.nodes)
        period = self.p1.period(np.array([0.05, 0.0, 0.0, 0.0, 0.0, -0.05, -0.08, 0.02]))
        same = self.flex.deformed(period.assembly, zero, zero)
        for before, after in zip(period.assembly.wings, same.wings):
            for name in ("leading_edge", "trailing_edge", "cp", "area", "chord_cp"):
                self.assertTrue(np.array_equal(getattr(before, name), getattr(after, name)), name)


if __name__ == "__main__":
    unittest.main()
