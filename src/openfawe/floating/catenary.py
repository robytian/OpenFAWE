"""Static elastic catenary of a multi-segment mooring leg with a frictionless seabed (OF-0011 revision 5, M-0).

A leg runs from the anchor (A) to the fairlead (F) through segments of unstretched length L, submerged weight per
unstretched length w (N/m) and axial stiffness EA, joined at massless free connections. Irvine's elastic catenary,
written in unstretched arc length: for a suspended segment with horizontal tension H and vertical tension V_top at its
upper end (V_bot = V_top - w L at its lower end)

    x = H/w [asinh(V_top/H) - asinh(V_bot/H)] + H L / EA
    z = H/w [sqrt(1 + (V_top/H)^2) - sqrt(1 + (V_bot/H)^2)] + (V_top^2 - V_bot^2) / (2 EA w).

On a frictionless seabed H is the same in the lying part (V = 0), which stretches by H/EA. The anchor may be above the
seabed (KiteFAST's are 2.75 m above it): if the lowest point of the suspended lowest segment would lie below the seabed,
that segment rises from the seabed to the anchor along a catenary with its vertex on the seabed, lies on the seabed,
and rises again towards the upper segments. Only the lowest segment (the chain) may touch the seabed.

``w`` follows MoorDyn's definition: (mass per length in air - rho pi d^2 / 4) g.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    L: float
    w: float
    EA: float


def submerged_weight(mass_per_length, diameter, rho=1025.0, g=9.81):
    return (mass_per_length - rho * math.pi * diameter ** 2 / 4.0) * g


def suspended(H, V_top, s):
    """Spans (x, z) from the lower to the upper end of a suspended segment, and V at the lower end."""
    V_bot = V_top - s.w * s.L
    x = H / s.w * (math.asinh(V_top / H) - math.asinh(V_bot / H)) + H * s.L / s.EA
    z = (H / s.w * (math.sqrt(1.0 + (V_top / H) ** 2) - math.sqrt(1.0 + (V_bot / H) ** 2))
         + (V_top ** 2 - V_bot ** 2) / (2.0 * s.EA * s.w))
    return x, z, V_bot


def _rise(H, s, height):
    """Arc length of a catenary with its vertex on the seabed that rises ``height`` (Newton)."""
    a = H / s.w

    def f(L):
        return a * (math.sqrt(1.0 + (L / a) ** 2) - 1.0) + s.w * L * L / (2.0 * s.EA) - height
    L = math.sqrt(2.0 * a * height + height * height) if height > 0.0 else 0.0
    for _ in range(60):
        d = L / (a * math.sqrt(1.0 + (L / a) ** 2)) + s.w * L / s.EA
        step = f(L) / d if d > 0.0 else 0.0
        L -= step
        if abs(step) < 1e-14 * max(1.0, L):
            break
    return L


def leg_spans(H, V_F, segments, anchor_height):
    """Horizontal and vertical spans from the anchor to the fairlead for the end forces (H, V_F) at the fairlead.
    ``segments`` from the anchor upwards; ``anchor_height`` = anchor height above the seabed (>= 0).
    Returns (X, Z, info)."""
    X = Z = 0.0
    V = V_F
    for s in reversed(segments[1:]):
        x, z, V = suspended(H, V, s)
        X, Z = X + x, Z + z
    s = segments[0]
    V_j = V
    V_A = V_j - s.w * s.L
    info = dict(V_junction=V_j, contact=False, lying=0.0)
    if V_A >= 0.0:
        x, z, _ = suspended(H, V_j, s)
        return X + x, Z + z, info
    # vertex inside the lowest segment; its depth below the anchor
    drop = H / s.w * (math.sqrt(1.0 + (V_A / H) ** 2) - 1.0) + V_A ** 2 / (2.0 * s.EA * s.w)
    if drop <= anchor_height:
        x, z, _ = suspended(H, V_j, s)
        return X + x, Z + z, info
    s_j = V_j / s.w                                                # suspended length from the seabed to the junction
    s_a = _rise(H, s, anchor_height)                               # from the seabed up to the anchor
    lying = s.L - s_j - s_a
    if lying < 0.0:
        raise ValueError("inconsistent seabed contact")
    x_j, z_j, _ = suspended(H, V_j, Segment(s_j, s.w, s.EA))
    x_a = H / s.w * math.asinh(s.w * s_a / H) + H * s_a / s.EA
    info.update(contact=True, lying=lying, s_anchor=s_a, s_junction=s_j)
    return X + x_j + lying * (1.0 + H / s.EA) + x_a, Z + z_j - anchor_height, info


def solve_leg(X, Z, segments, anchor_height, guess=(1e5, 1e5), tol=1e-12, iters=100):
    """Fairlead end forces (H, V_F) that give the spans (X, Z) (Newton on both, central-difference Jacobian)."""
    H, V = float(guess[0]), float(guess[1])
    for _ in range(iters):
        x, z, _ = leg_spans(H, V, segments, anchor_height)
        r = (x - X, z - Z)
        if max(abs(r[0]), abs(r[1])) < tol * max(1.0, abs(X), abs(Z)):
            break
        hH, hV = 1e-6 * H, 1e-6 * max(abs(V), H)
        xa, za, _ = leg_spans(H + hH, V, segments, anchor_height)
        xb, zb, _ = leg_spans(H - hH, V, segments, anchor_height)
        xc, zc, _ = leg_spans(H, V + hV, segments, anchor_height)
        xd, zd, _ = leg_spans(H, V - hV, segments, anchor_height)
        J = ((xa - xb) / (2 * hH), (xc - xd) / (2 * hV)), ((za - zb) / (2 * hH), (zc - zd) / (2 * hV))
        det = J[0][0] * J[1][1] - J[0][1] * J[1][0]
        dH = (J[1][1] * r[0] - J[0][1] * r[1]) / det
        dV = (-J[1][0] * r[0] + J[0][0] * r[1]) / det
        lam = 1.0
        while H - lam * dH <= 0.0:
            lam *= 0.5
        H, V = H - lam * dH, V - lam * dV
    x, z, info = leg_spans(H, V, segments, anchor_height)
    info.update(residual=max(abs(x - X), abs(z - Z)))
    return H, V, info


def kitefast_leg(rho=1025.0, g=9.81):
    """The KiteFAST leg (``kitefast_mooring``): chain 490 m from the anchor, wire 80 m to the fairlead."""
    from . import kitefast_mooring as KM
    t = {lt["name"]: lt for lt in KM.LINE_TYPES}
    seg = []
    for name, length in (("chain", 490.0), ("wire", 80.0)):
        lt = t[name]
        seg.append(Segment(length, submerged_weight(lt["w"], lt["d"], rho, g), lt["EA"]))
    return seg
