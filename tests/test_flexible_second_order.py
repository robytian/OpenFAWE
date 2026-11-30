"""OF-0012 addendum 21 (B5-K1): the modal structure's second-order kinematics in ``openfawe.flight.flexible`` - the
finite rotation and its tangent operator, the inextensible chain along the structure's tree, the velocity as the
geometry's derivative, the generalised forces as its transpose; the default (linear) left as it was."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"tests"))

from openfawe.aero.aircraft import WingAssembly  # noqa: E402
from openfawe.aero.wing import Wing  # noqa: E402
from openfawe.flight import flexible as FX  # noqa: E402
from openfawe.structure.modal import ModalBasis  # noqa: E402

import test_flight_flexible as TF  # noqa: E402

MODES_FILE = ROOT/"cases/structure/m600_modes_n4.npz"
TREE_FILE = ROOT/"cases/structure/m600_tree_n4.json"


def matrix(theta):
    """R(theta) written out on its own: I + sin(phi) K + (1 - cos(phi)) K^2."""
    phi = float(np.linalg.norm(theta))
    if phi == 0.0:
        return np.eye(3)
    k = np.asarray(theta, float)/phi
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(phi)*K + (1.0 - np.cos(phi))*K@K


class Rotations(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def test_rotate_is_the_finite_rotation(self):
        thetas = np.concatenate([self.rng.normal(size=(20, 3)), self.rng.normal(size=(5, 3))*1e-5, np.zeros((1, 3)),
                                 [[0.0, 0.0, 3.0]]])
        vectors = self.rng.normal(size=(len(thetas), 3))
        want = np.array([matrix(t)@v for t, v in zip(thetas, vectors)])
        np.testing.assert_allclose(FX.rotate(thetas, vectors), want, rtol=0, atol=1e-13)
        np.testing.assert_allclose(np.linalg.norm(FX.rotate(thetas, vectors), axis=1), np.linalg.norm(vectors, axis=1), rtol=1e-13)
        one = FX.rotate(thetas[3], vectors[:4])                              # one rotation, several vectors
        np.testing.assert_allclose(one, vectors[:4]@matrix(thetas[3]).T, rtol=0, atol=1e-13)

    def test_the_series_meet_the_closed_forms(self):
        direction = np.array([0.3, -0.5, 0.81])/np.linalg.norm([0.3, -0.5, 0.81])
        for phi in (1e-9, 1e-3, 0.3, 0.33):
            theta, v = phi*direction, np.array([0.2, 1.0, -0.4])
            np.testing.assert_allclose(FX.rotate(theta, v), matrix(theta)@v, rtol=0, atol=1e-15)
        for phi in (0.0, 1e-9, 1e-3, 0.3162, 0.3163, 0.4, 2.0):              # T as its own series: sum of [theta]x^k/(k+1)!;
            theta, v = phi*direction, np.array([1.0, 2.0, 3.0])
            for sign, transpose in ((1.0, False), (-1.0, True)):
                term, total, factorial = v.copy(), v.copy(), 1.0
                for k in range(1, 40):                                      # 0.3162..: either side of the switch
                    term, factorial = sign*np.cross(theta, term), factorial*(k + 1)
                    total = total + term/factorial
                np.testing.assert_allclose(FX.tangent(theta, v, transpose=transpose), total, rtol=0, atol=2e-14)

    def test_the_tangent_is_the_rotation_s_derivative(self):
        for scale in (1.0, 0.2, 1e-4, 0.0):
            theta, rate, v = self.rng.normal(size=3)*scale, self.rng.normal(size=3), self.rng.normal(size=3)
            h = 1e-6
            numeric = (FX.rotate(theta + h*rate, v) - FX.rotate(theta - h*rate, v))/(2.0*h)
            omega = FX.tangent(theta, rate)
            np.testing.assert_allclose(np.cross(omega, FX.rotate(theta, v)), numeric, rtol=0, atol=1e-8)

    def test_the_transpose(self):
        thetas = self.rng.normal(size=(6, 3))*0.7
        a, b = self.rng.normal(size=(6, 3)), self.rng.normal(size=(6, 3))
        left = np.einsum("nc,nc->n", a, FX.tangent(thetas, b))
        right = np.einsum("nc,nc->n", b, FX.tangent(thetas, a, transpose=True))
        np.testing.assert_allclose(left, right, rtol=1e-13)


def cantilever(segments=20, length=10.0):
    """A straight beam along the structure's +y from a root at the origin, one 'mode': the linear field of a constant
    curvature about x - theta = (s, 0, 0), u = (0, 0, s^2/2) - so q is the curvature. One wing along it."""
    s = np.linspace(0.0, length, segments + 1)
    positions = np.column_stack([np.zeros_like(s), s, np.zeros_like(s)])
    translation = np.column_stack([np.zeros_like(s), np.zeros_like(s), 0.5*s**2])[None]
    rotation = np.column_stack([s, np.zeros_like(s), np.zeros_like(s)])[None]
    basis = ModalBasis(np.array([1.0]), translation, rotation, np.arange(len(s)), positions, np.array(["beam"]*len(s)),
                       np.zeros((1, 3, 3)), np.array([0.05]), dict(made_up=True))
    le = np.column_stack([np.full_like(s, -0.25), s, np.zeros_like(s)])        # body axes: x aft
    assembly = WingAssembly((Wing(le, le + [1.0, 0.0, 0.0]),), ("Wing",))
    return basis, assembly, s, np.arange(-1, segments)


class Chain(unittest.TestCase):                                               # B5-K1 (a)
    def test_plane_bending_is_the_arc(self):
        basis, assembly, s, tree = cantilever()
        length, tip = s[-1], 0.3
        curvature = tip/length
        flex = FX.FlexibleSurfaces(basis, assembly, {"Wing": "beam"}, tree=tree, kinematics="second")
        u, theta = flex.displacement(np.array([curvature]))
        arc = np.column_stack([np.zeros_like(s), np.sin(curvature*s)/curvature, (1.0 - np.cos(curvature*s))/curvature])*FX.FLIP
        linear, second = flex.nodes + u, flex.nodes + flex.total(u, theta)
        self.assertLessEqual(np.linalg.norm(second - arc, axis=1).max(), 1e-3*length)
        self.assertGreater(np.linalg.norm(linear[-1] - arc[-1]), 1e-2*length)       # the linear field: 1.5 % of the length
        change = np.linalg.norm(np.diff(second, axis=0), axis=1)/np.diff(s) - 1.0
        self.assertLessEqual(np.abs(change).max(), 1e-3)
        self.assertGreater((np.linalg.norm(np.diff(linear, axis=0), axis=1)/np.diff(s) - 1.0).max(), 0.04)
        moved = flex.deformed(assembly, flex.total(u, theta), theta)               # the surface turns with the beam:
        chord = moved.wings[0].trailing_edge - moved.wings[0].leading_edge         # chords keep their length and stay
        np.testing.assert_allclose(np.linalg.norm(chord, axis=1), 1.0, rtol=1e-13)  # along x (the bending is about x)
        np.testing.assert_allclose(chord[:, 1:], 0.0, atol=1e-13)

    def test_a_rigid_field_moves_everything_rigidly(self):
        a, b = np.array([[0.02, -0.01, 0.03]]), np.array([[0.25, -0.1, 0.15]])
        basis, assembly = TF.rigid_basis(a, b), TF.surfaces()
        tree = np.arange(-1, len(basis.labels) - 1)                               # any tree will do for a rigid field
        tree[8], tree[16] = 0, 3
        points = np.concatenate([np.concatenate([w.leading_edge, w.trailing_edge]) for w in assembly.wings])

        def spread(flex):
            u, theta = flex.displacement(np.array([1.0]))
            moved = flex.deformed(assembly, flex.total(u, theta), theta)
            now = np.concatenate([np.concatenate([w.leading_edge, w.trailing_edge]) for w in moved.wings])
            return np.abs(np.linalg.norm(now[:, None] - now[None], axis=2) - np.linalg.norm(points[:, None] - points[None], axis=2)).max()
        self.assertLessEqual(spread(FX.FlexibleSurfaces(basis, assembly, tree=tree, kinematics="second")), 1e-13)
        self.assertGreater(spread(FX.FlexibleSurfaces(basis, assembly)), 1e-2)      # linear: distances stretch

    def test_refusals_and_the_default(self):
        basis, assembly, s, tree = cantilever()
        with self.assertRaises(ValueError):
            FX.FlexibleSurfaces(basis, assembly, {"Wing": "beam"}, kinematics="second")
        with self.assertRaises(ValueError):
            FX.FlexibleSurfaces(basis, assembly, {"Wing": "beam"}, tree=tree, kinematics="third")
        for bad in (np.full(len(s), -1), np.concatenate([[-1], np.arange(len(s) - 1)])[:-1],
                    np.concatenate([[-1, 2, 1], np.arange(2, len(s) - 1)])):
            with self.assertRaises(ValueError):
                FX.FlexibleSurfaces(basis, assembly, {"Wing": "beam"}, tree=bad, kinematics="second")
        linear = FX.FlexibleSurfaces(basis, assembly, {"Wing": "beam"}, tree=tree)   # a tree alone changes nothing
        u, theta = linear.displacement(np.array([0.01]))
        self.assertIs(linear.total(u, theta), u)
        self.assertIs(linear.total_rate(u, theta, theta), u)
        self.assertIs(linear.spin(theta, u), u)
        self.assertIs(linear.modal_moments(u, theta, theta), theta)
        self.assertFalse(linear.second)


class M600Second(unittest.TestCase):                                           # B5-K1 (b)-(e)
    @classmethod
    def setUpClass(cls):
        from openfawe.flight.platform_surfaces import default_p1
        cls.basis = ModalBasis.load(MODES_FILE)
        cls.p1 = default_p1(ROOT)
        cls.tree = FX.structure_tree(TREE_FILE, cls.basis)
        cls.flex = FX.FlexibleSurfaces(cls.basis, cls.p1.assembly, tree=cls.tree, kinematics="second")
        cls.linear = FX.FlexibleSurfaces(cls.basis, cls.p1.assembly)
        rng = np.random.default_rng(21)
        q = rng.normal(size=cls.basis.modes)/(1.0 + np.arange(cls.basis.modes))**1.5
        cls.q = q*0.2/np.linalg.norm(cls.flex.displacement(q)[1], axis=1).max()        # the largest nodal rotation 0.2 rad
        cls.v = rng.normal(size=cls.basis.modes)/(1.0 + np.arange(cls.basis.modes))**1.5
        cls.assembly = cls.p1.period(np.array([0.03, 0.0, 0.0, 0.0, 0.0, -0.02, 0.08, 0.02])).assembly

    def state(self, q, flex=None):
        flex = self.flex if flex is None else flex
        u, theta = flex.displacement(q)
        whole = flex.total(u, theta)
        return whole, theta, flex.deformed(self.assembly, whole, theta)

    def test_the_tree_file(self):
        data = json.loads(TREE_FILE.read_text(encoding="utf-8"))
        self.assertEqual(data["format"], FX.TREE_FORMAT)
        self.assertEqual(int(data["root"]), int(self.basis.meta["mip_node"]))
        self.assertEqual(data["meta"]["model_file_sha256"], self.basis.meta["model_file_sha256"])
        self.assertEqual(int(np.count_nonzero(self.tree == -1)), 1)
        self.assertEqual(int(self.basis.labels[int(np.flatnonzero(self.tree == -1)[0])]), int(self.basis.meta["mip_node"]))
        kinds = np.asarray(self.basis.components).astype(str)
        across = {(kinds[n], kinds[p]) for n, p in enumerate(self.tree) if p >= 0 and kinds[n] != kinds[p]}
        self.assertIn(("wing_port", "fuselage"), across)
        self.assertIn(("pylon_starboard_2", "wing_starboard"), across)
        self.assertIn(("horizontal_stabilizer_port", "vertical_stabilizer"), across)
        self.assertIn(("rotor_assembly_port_1_upper", "pylon_port_1"), across)
        self.assertEqual(len(across), 9 + 8)                                 # nine joints of beams, eight rotor assemblies
        self.assertLess(np.linalg.norm(self.flex._segment, axis=1).max(), 1.1)
        with self.assertRaises(ValueError):
            FX.structure_tree(dict(data, labels=data["labels"][::-1]), self.basis)
        with self.assertRaises(ValueError):
            FX.structure_tree(dict(data, format="something-else"), self.basis)

    def test_the_state_is_out_of_the_linear_range(self):
        u, theta = self.flex.displacement(self.q)
        self.assertAlmostEqual(np.linalg.norm(theta, axis=1).max(), 0.2, places=12)
        self.assertGreater(np.linalg.norm(self.flex.second_order(theta), axis=1).max(), 1e-2)

    def test_the_velocity_is_the_geometry_s_derivative(self):                 # (b)
        whole, theta, moved = self.state(self.q)
        u_rate, theta_rate = self.flex.displacement(self.v)
        rate = self.flex.total_rate(u_rate, theta, theta_rate)
        spin = self.flex.spin(theta, theta_rate)
        _, fractions = self.flex.corners(moved)
        h = 1e-6
        ahead, behind = (self.flex.corners(self.state(self.q + sign*h*self.v)[2])[0] for sign in (1.0, -1.0))
        numeric = (ahead - behind)/(2.0*h)                                    # [panels, 4, 3]
        worst = scale = 0.0
        for chord_fraction in (0.0, 0.25, 0.75, 1.0):
            have = self.flex.velocity(moved, whole, rate, spin, chord_fraction)
            want = np.einsum("jc,jcx->jx", self.flex.weights(fractions, chord_fraction), numeric)
            worst, scale = max(worst, np.abs(have - want).max()), max(scale, np.abs(want).max())
        self.assertLessEqual(worst/scale, 1e-6)
        node_numeric = (self.state(self.q + h*self.v)[0] - self.state(self.q - h*self.v)[0])/(2.0*h)
        self.assertLessEqual(np.abs(rate - node_numeric).max()/np.abs(rate).max(), 1e-6)
        without = self.flex.velocity(moved, whole, u_rate, theta_rate, 0.25)   # the linear rates on this geometry: not it
        self.assertGreater(np.abs(without - np.einsum("jc,jcx->jx", self.flex.weights(fractions, 0.25), numeric)).max()/scale, 1e-3)

    def test_the_forces_are_the_velocity_s_transpose(self):                   # (c) and (d)
        rng = np.random.default_rng(22)
        whole, theta, moved = self.state(self.q)
        u_rate, theta_rate = self.flex.displacement(self.v)
        rate, spin = self.flex.total_rate(u_rate, theta, theta_rate), self.flex.spin(theta, theta_rate)
        force, couple = rng.normal(size=(self.flex.panels, 3))*1000.0, rng.normal(size=(self.flex.panels, 3))*100.0
        F, M = self.flex.nodal_loads(moved, whole, force, couple)
        total_f, total_m = self.flex.totals(F, M, whole)                      # (d)
        want_f, want_m = force.sum(axis=0), (np.cross(moved.cp, force) + couple).sum(axis=0)
        self.assertLessEqual(np.abs(total_f - want_f).max()/np.abs(want_f).max(), 1e-12)
        self.assertLessEqual(np.abs(total_m - want_m).max()/np.abs(want_m).max(), 1e-12)
        Q = self.flex.generalised_force(F, self.flex.modal_moments(F, M, theta))
        _, fractions = self.flex.corners(moved)
        weights = self.flex.weights(fractions, 0.25)
        power = (np.einsum("jx,jx->", force, self.flex.velocity(moved, whole, rate, spin, 0.25))
                 + np.einsum("jc,jx,jcx->", weights, couple, spin[self.flex.corner_owner]))
        self.assertLessEqual(abs(Q@self.v - power)/abs(power), 1e-12)
        linear_moments = self.flex.generalised_force(F, M)                    # without the second-order moments: not it
        self.assertGreater(abs(linear_moments@self.v - power)/abs(power), 1e-4)
        kinds = np.asarray(self.basis.components).astype(str)                 # point loads the structure carries
        for component, place, push in (("wing_port", [0.15, -5.88, -0.13], [300.0, 6.0e4, 8.0e4]),
                                       ("wing_starboard", [0.15, 5.87, -0.13], [300.0, -6.0e4, 8.0e4]),
                                       ("pylon_starboard_2", [-1.6, 3.64, 1.2], [-4000.0, 0.0, 300.0])):
            node = self.flex.node_of(component, place)
            self.assertEqual(kinds[node], component)
            F1, M1 = self.flex.carried_point_load(node, place, theta, push)
            Q1 = self.flex.generalised_force(F1, self.flex.modal_moments(F1, M1, theta))
            arm = FX.rotate(theta[node], np.asarray(place) - self.flex.nodes[node])
            power1 = np.asarray(push)@(rate[node] + np.cross(spin[node], arm))
            self.assertLessEqual(abs(Q1@self.v - power1)/abs(power1), 1e-12)
            f1, m1 = self.flex.totals(F1, M1, whole)
            np.testing.assert_allclose(f1, push, rtol=1e-13)
            np.testing.assert_allclose(m1, np.cross(self.flex.nodes[node] + whole[node] + arm, push), rtol=1e-12)

    def test_the_inboard_pull_of_the_bridle_legs_softens_the_wing(self):
        """The segments' term is a geometric stiffness: two inboard forces on a wing bent upward do work that the
        linear map does not have, of the sign that bends it further."""
        mode = 0                                                              # the first mode: symmetric bending
        tips = [self.flex.node_of(c, [0.0, y, 0.0]) for c, y in (("wing_port", -12.8), ("wing_starboard", 12.8))]
        q = np.zeros(self.basis.modes)
        q[mode] = 1.0/self.flex.shape_u[mode][tips[1], 2]                     # the starboard tip one metre up
        whole, theta, _ = self.state(q)
        self.assertTrue(all(whole[t, 2] > 0.1 for t in tips))                 # bent upward
        self.assertTrue(whole[tips[0], 1] > 0.0 > whole[tips[1], 1])          # and the tips drawn inboard
        Q = np.zeros(self.basis.modes)
        for component, y in (("wing_port", -5.88), ("wing_starboard", 5.87)):
            place = [0.15, y, -0.13]
            node = self.flex.node_of(component, place)
            F, M = self.flex.carried_point_load(node, place, theta, [0.0, -np.sign(y)*5.0e4, 0.0])
            Q += self.flex.generalised_force(F, self.flex.modal_moments(F, M, theta))
            Q -= self.linear.generalised_force(*self.linear.point_load(node, place, np.zeros_like(whole), [0.0, -np.sign(y)*5.0e4, 0.0]))
        self.assertGreater(Q[mode]*q[mode], 0.0)

    def test_the_small_limit_is_the_linear_map(self):                         # (e)
        rng = np.random.default_rng(23)
        q = self.q*(1e-4/0.2)
        whole, theta, moved = self.state(q)
        u, theta_l, moved_l = self.state(q, self.linear)
        worst = max(np.abs(a.leading_edge - b.leading_edge).max() for a, b in zip(moved.wings, moved_l.wings))
        worst = max(worst, max(np.abs(a.trailing_edge - b.trailing_edge).max() for a, b in zip(moved.wings, moved_l.wings)))
        self.assertLessEqual(worst, 1e-6)
        force, couple = rng.normal(size=(self.flex.panels, 3))*1000.0, rng.normal(size=(self.flex.panels, 3))*100.0
        F, M = self.flex.nodal_loads(moved, whole, force, couple)
        Q = self.flex.generalised_force(F, self.flex.modal_moments(F, M, theta))
        Q_l = self.linear.generalised_force(*self.linear.nodal_loads(moved_l, u, force, couple))
        self.assertLessEqual(np.abs(Q - Q_l).max()/np.abs(Q_l).max(), 1e-3)
        zero = np.zeros(self.basis.modes)                                     # and at zero they are the same surfaces
        for a, b in zip(self.state(zero)[2].wings, self.state(zero, self.linear)[2].wings):
            np.testing.assert_allclose(a.leading_edge, b.leading_edge, rtol=0, atol=1e-15)


class FlightSecond(unittest.TestCase):
    """``FlexibleFlight`` with the second-order kinematics on the made-up structure: the option reaches every load."""

    def flight(self, **kw):
        a = np.array([[0.0, 0.0, 0.3], [0.1, 0.0, 0.0]])
        b = np.array([[0.2, 0.0, 0.0], [0.0, 0.15, 0.1]])
        basis = TF.rigid_basis(a, b, rotors=True)
        axes = np.tile([-1.0, 0.0, 0.0], (4, 1))
        return FX.FlexibleFlight(basis, TF.surfaces(), [[0.1, -2.0, -0.1], [0.1, 2.0, -0.1]], TF.ROTORS_BODY, axes, **kw)

    def tree(self):
        tree = np.arange(-1, 21)                                              # 16 wing nodes, 2 of the fin, 4 rotors
        tree[8], tree[16], tree[18:] = 0, 3, [2, 2, 12, 12]
        return tree

    def test_the_option(self):
        linear, second = self.flight(), self.flight(kinematics="second", tree=self.tree())
        self.assertNotIn("kinematics", linear.settings())
        self.assertEqual(second.settings()["kinematics"], "second")
        self.assertIn("second-order kinematics", second.settings()["model"])
        self.assertNotIn("second-order", linear.settings()["model"])
        with self.assertRaises(ValueError):
            self.flight(kinematics="second")
        fields = {}
        for name, flight in (("linear", linear), ("second", second)):
            flight.state.q = np.array([0.4, -0.3])
            flight.state.v = np.array([0.2, 0.5])
            flight.started = True
            flight.begin()
            moved = flight.surfaces(TF.surfaces())
            panels = sum(w.panels for w in moved.wings)
            flight.aero_loads(moved, np.tile([0.0, 30.0, 800.0], (panels, 1)))
            flight.rotor_loads(np.array([900.0, 950.0, 1000.0, 1050.0]))
            flight.tether_loads(np.array([200.0, 0.0, -9000.0]), np.array([0.1, 0.0, -4.0]))
            flight.contact_loads([np.array([0.0, -1.0, -0.5])], [np.array([0.0, 100.0, 400.0])])
            fields[name] = (flight.q_aero.copy(), flight.q_rotor.copy(), flight.q_tether.copy(), flight.q_contact.copy(),
                            flight.advance(np.array([0.1, 0.2, -0.1]), 0.01))
        self.assertNotIn("flex_second_order_max_m", fields["linear"][4])
        self.assertGreater(fields["second"][4]["flex_second_order_max_m"], 1e-3)
        self.assertEqual(len(fields["second"][4]["flex_tip_inboard_m"]), 2)
        for k in range(4):                                                   # every load's Q is another one at this angle
            self.assertGreater(np.abs(fields["second"][k] - fields["linear"][k]).max(), 1e-6*np.abs(fields["linear"][k]).max())

    def test_the_rotors_moments_do_their_work(self):                         # addendum 23 (B5-G2)
        moments = np.random.default_rng(8).normal(size=(4, 3))*300.0
        for kw in (dict(), dict(kinematics="second", tree=self.tree())):
            flight = self.flight(rotor_moments=True, **kw)
            flight.state.q, flight.state.v, flight.started = np.array([0.4, -0.3]), np.array([0.2, 0.5]), True
            flight.begin()
            flight.rotor_loads(np.array([900.0, 950.0, 1000.0, 1050.0]))
            thrust_only = flight.q_rotor.copy()
            flight.rotor_moments(moments)
            np.testing.assert_array_equal(flight.q_rotor, thrust_only)             # the thrusts' term is not touched
            power = sum(float(m@flight.theta_rate[n]) for m, n in zip(moments, flight.rotor_nodes))
            self.assertAlmostEqual(flight.q_rotor_moment@flight.state.v, power, delta=1e-12*abs(power))
            fields = flight.advance(np.array([0.1, 0.2, -0.1]), 0.01)
            self.assertAlmostEqual(fields["flex_force_norms"]["rotor_moments"], np.linalg.norm(flight.q_rotor_moment))
            self.assertIs(flight.settings()["rotor_moments"], True)
            twin = self.flight(**kw)                                              # the same period without the option
            twin.state.q, twin.state.v, twin.started = np.array([0.4, -0.3]), np.array([0.2, 0.5]), True
            twin.begin()
            twin.rotor_loads(np.array([900.0, 950.0, 1000.0, 1050.0]))
            other = twin.advance(np.array([0.1, 0.2, -0.1]), 0.01)
            self.assertNotIn("rotor_moments", other["flex_force_norms"])
            self.assertNotIn("rotor_moments", twin.settings())
            self.assertGreater(np.abs(flight.state.q - twin.state.q).max(), 0.0)   # the moments moved the structure
            pushed = flight.state.v - twin.state.v                                 # ... the way their generalised force points:
            self.assertGreater(float(pushed@flight.q_rotor_moment), 0.0)           # added to the held Q, not taken from it
            np.testing.assert_array_equal(np.sign(pushed), np.sign(flight.q_rotor_moment))
            with self.assertRaises(ValueError):
                twin.rotor_moments(moments)
            with self.assertRaises(ValueError):
                flight.rotor_moments(moments[:3])

    def test_every_load_does_the_rigid_field_s_work(self):
        """The made-up modes are rigid fields, so with the second-order kinematics the structure moves as a rigid body
        and each load's Q.q' is the power of that load on the rigid motion about the tree's root."""
        flight = self.flight(kinematics="second", tree=self.tree())
        flex = flight.flex
        flight.state.q, flight.state.v, flight.started = np.array([0.4, -0.3]), np.array([0.2, 0.5]), True
        flight.begin()
        root = int(np.flatnonzero(flex.parent == -1)[0])
        centre, v_root, spin = flex.nodes[root] + flight.u[root], flight.u_rate[root], flight.theta_rate[root]
        np.testing.assert_allclose(flight.theta_rate, np.tile(spin, (len(flex.nodes), 1)), rtol=0, atol=1e-13)

        def power(point, force):
            return float(np.asarray(force)@(v_root + np.cross(spin, point - centre)))
        thrusts = np.array([900.0, 950.0, 1000.0, 1050.0])
        flight.rotor_loads(thrusts)
        want = sum(power(flex.nodes[n] + flight.u[n] + FX.rotate(flight.theta[n], c - flex.nodes[n]), t*axis)
                   for n, c, axis, t in zip(flight.rotor_nodes, flight.rotor_centres, flight.rotor_axes, thrusts))
        self.assertAlmostEqual(flight.q_rotor@flight.state.v, want, delta=1e-10*abs(want))
        force, knot = np.array([200.0, 0.0, -9000.0]), np.array([0.1, 0.0, -4.0])
        flight.tether_loads(force, knot)
        legs, *_ = FX.bridle_leg_forces(force, knot, flight.attachments)
        want = sum(power(flex.nodes[n] + flight.u[n] + FX.rotate(flight.theta[n], place - flex.nodes[n]), leg)
                   for n, place, leg in zip(flight.attachment_nodes, flight.attachments, legs))
        self.assertAlmostEqual(flight.q_tether@flight.state.v, want, delta=1e-10*abs(want))
        moved = flight.surfaces(TF.surfaces())
        panels = sum(w.panels for w in moved.wings)
        loads = np.random.default_rng(3).normal(size=(panels, 3))*500.0
        flight.aero_loads(moved, loads)
        want = sum(power(point, load) for point, load in zip(moved.cp, loads))
        self.assertAlmostEqual(flight.q_aero@flight.state.v, want, delta=1e-10*abs(want))
        elastic = flight.elastic(moved, np.eye(3))(moved)                    # what the solver is given: the rigid motion's
        np.testing.assert_allclose(elastic(moved.cp), v_root + np.cross(spin, moved.cp - centre), rtol=0, atol=1e-12)  # velocity


if __name__ == "__main__":
    unittest.main()
