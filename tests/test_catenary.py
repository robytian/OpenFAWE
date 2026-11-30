"""OF-0011 revision 5, M-0: the elastic catenary with seabed (``openfawe.floating.catenary``) - round trips (end forces
-> spans -> end forces) within 1e-10, and the closed-form spans against a direct integration of the elastic catenary
equations along the unstretched arc length."""
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from openfawe.floating import catenary as CT  # noqa: E402


def integrate(H, V_top, s, n=20000):
    """dx/ds = H/T + H/EA, dz/ds = V/T + V/EA, V(s) = V_bot + w s, from the lower end (RK4 on a smooth integrand)."""
    V_bot = V_top - s.w * s.L
    h = s.L / n

    def f(sv):
        V = V_bot + s.w * sv
        T = math.hypot(H, V)
        return H / T + H / s.EA, V / T + V / s.EA
    x = z = 0.0
    for i in range(n):
        a = i * h
        k1, k2, k3, k4 = f(a), f(a + 0.5 * h), f(a + 0.5 * h), f(a + h)
        x += h / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        z += h / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return x, z


class Catenary(unittest.TestCase):
    def test_closed_form_against_integration(self):
        for s, H, V in ((CT.Segment(490.0, 1072.3, 5.83376e8), 8.0e4, 3.0e5), (CT.Segment(80.0, 171.4, 1.9796e8), 1.2e5, 2.0e4),
                        (CT.Segment(300.0, 500.0, 1e7), 5.0e4, -1.0e4)):
            x, z, _ = CT.suspended(H, V, s)
            xi, zi = integrate(H, V, s)
            self.assertLess(abs(x - xi), 1e-8 * s.L)
            self.assertLess(abs(z - zi), 1e-8 * s.L)

    def test_round_trip_suspended(self):
        seg = [CT.Segment(300.0, 500.0, 1e7)]
        for H, V in ((5.0e4, 2.0e5), (2.0e5, 1.6e5), (1.0e4, 1.6e5)):
            X, Z, info = CT.leg_spans(H, V, seg, anchor_height=1e6)       # seabed far below: suspended
            self.assertFalse(info["contact"])
            H2, V2, _ = CT.solve_leg(X, Z, seg, anchor_height=1e6, guess=(0.7 * H, 1.2 * V))
            self.assertLess(abs(H2 / H - 1.0), 1e-10)
            self.assertLess(abs(V2 / V - 1.0), 1e-10)

    def test_round_trip_with_seabed(self):
        seg = CT.kitefast_leg()
        for H, V in ((4.0e4, 1.5e5), (9.0e4, 2.5e5), (2.0e5, 3.5e5)):
            X, Z, info = CT.leg_spans(H, V, seg, anchor_height=2.75)
            self.assertTrue(info["contact"])
            H2, V2, _ = CT.solve_leg(X, Z, seg, anchor_height=2.75, guess=(1.0e5, 2.0e5))
            self.assertLess(abs(H2 / H - 1.0), 1e-10)
            self.assertLess(abs(V2 / V - 1.0), 1e-10)


if __name__ == "__main__":
    unittest.main()
