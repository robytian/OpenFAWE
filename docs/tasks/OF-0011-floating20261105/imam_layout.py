"""OF-0011 revision 7 addendum 16 (IMAM Q2): the three shared-mooring layouts of N OC3 spars - geometry, the farm-level
MoorDyn file (FAST.Farm's format; ``openfawe.floating.moordyn_farm`` reads it), the designs and the check Y-1.

  imam_layout.py design OUT [--spacing 400]   the shared line for (H, V) and (H, V/2) and L3's middle anchor line
  imam_layout.py y1 OUT [--spacing 400]       Y-1 for L2, L3 and L4 at rest (needs OUT/designs.json from ``design``)

Layouts (wind along +x; spacing S; OC3's line type, depth, fairlead and anchor radii, line length - F4c's constants):
* L2, two downwind: units at x = -S/2, +S/2; one shared line (two halves and a clump at its middle) from unit 1's
  fairlead at 0 deg to unit 2's at 180 deg; each unit two OC3 anchor lines at the shared line's azimuth +-120 deg.
* L3, three in tandem: units at x = -S, 0, +S; shared lines 1-2 and 2-3 as L2's; the end units as L2's; the middle unit
  two anchor lines across the wind (90, 270 deg), their length designed for half an OC3 line's vertical force.
* L4, a square of side S: units at the corners (1 (-,-), 2 (+,-), 3 (+,+), 4 (-,+)), shared lines along the four sides;
  each corner two OC3 anchor lines at +-45 deg about its outward diagonal (perpendicular, each opposite one shared
  line); the shared lines designed for (H, V/2) of an OC3 line so that each spar carries one OC3 spar's vertical load.
The shared line's design is F4c-M0's (Newton's method on half length and clump mass, every evaluation MoorDyn-C's
dynamic relaxation for the whole TmaxIC), here for a given target and spacing. F4c's code is only imported.
Reads no field or flight data.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (REPO/"src", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import f4c  # noqa: E402  (constants, the line type, the clump, MoorDyn-C at rest)

LAYOUTS = ("L2", "L3", "L4")
SPACING_M = 400.0
M0_TARGET = tuple(json.loads(f4c.M0_RECEIPT.read_text(encoding="utf-8"))["target_relaxed"]) \
    if f4c.M0_RECEIPT.exists() else None          # one OC3 line's fairlead (H, V) at rest, relaxed (F4c-M0)


def units(name, spacing=SPACING_M, mid_anchor_m=None):
    """{unit: dict(x, y, anchors=[(azimuth deg, length m)], shared={peer: azimuth deg})}."""
    S, L = float(spacing), f4c.LINE_L
    if name == "L2":
        return {1: dict(x=-S/2, y=0.0, anchors=[(120.0, L), (240.0, L)], shared={2: 0.0}),
                2: dict(x=+S/2, y=0.0, anchors=[(300.0, L), (60.0, L)], shared={1: 180.0})}
    if name == "L3":
        if mid_anchor_m is None:
            raise ValueError("L3 needs the middle unit's anchor line length (the design)")
        return {1: dict(x=-S, y=0.0, anchors=[(120.0, L), (240.0, L)], shared={2: 0.0}),
                2: dict(x=0.0, y=0.0, anchors=[(90.0, float(mid_anchor_m)), (270.0, float(mid_anchor_m))],
                        shared={1: 180.0, 3: 0.0}),
                3: dict(x=+S, y=0.0, anchors=[(60.0, L), (300.0, L)], shared={2: 180.0})}
    if name == "L4":
        h = S/2
        return {1: dict(x=-h, y=-h, anchors=[(180.0, L), (270.0, L)], shared={2: 0.0, 4: 90.0}),
                2: dict(x=+h, y=-h, anchors=[(270.0, L), (0.0, L)], shared={1: 180.0, 3: 90.0}),
                3: dict(x=+h, y=+h, anchors=[(0.0, L), (90.0, L)], shared={2: 270.0, 4: 180.0}),
                4: dict(x=-h, y=+h, anchors=[(90.0, L), (180.0, L)], shared={3: 0.0, 1: 270.0})}
    raise ValueError(f"layout {name!r}: one of {LAYOUTS}")


def shared_pairs(layout):
    """The shared lines as (a, b), a < b, in a fixed order."""
    return sorted({tuple(sorted((a, b))) for a, u in layout.items() for b in u["shared"]})


def farm_text(layout, shared_design, title="IMAM layout (OF-0011 rev 7 add 16)", rotation_rad=0.0):
    """The farm-level MoorDyn file: per unit its anchor lines (anchor at the anchor radius from the unit's centre, the
    fairlead on the spar); then every shared line as two halves from each fairlead to a clump at the middle.
    ``shared_design`` = (half length m, clump mass kg). ``rotation_rad`` turns the whole layout about z (the layout's +x
    onto the downwind direction in OpenFAST's axes, as F4c's)."""
    points, lines = [], []
    c, s = math.cos(rotation_rad), math.sin(rotation_rad)

    def point(kind, x, y, z, extra="0  0  0  0"):
        x, y = c*x - s*y, s*x + c*y
        points.append(f"{len(points) + 1:<6d} {kind:<10s} {x:12.5f} {y:12.5f} {z:10.4f}  {extra}")
        return len(points)
    fair = {}
    for n, u in layout.items():
        for az, length in u["anchors"]:
            a = math.radians(az)
            anchor = point("fixed", u["x"] + f4c.ANCHOR_R*math.cos(a), u["y"] + f4c.ANCHOR_R*math.sin(a), -f4c.DEPTH_M)
            lead = point(f"Turbine{n}", f4c.FAIR_R*math.cos(a), f4c.FAIR_R*math.sin(a), f4c.FAIR_Z)
            lines.append((anchor, lead, float(length), f4c.LINE_SEGS))
        for peer, az in sorted(u["shared"].items()):
            a = math.radians(az)
            fair[(n, peer)] = point(f"Turbine{n}", f4c.FAIR_R*math.cos(a), f4c.FAIR_R*math.sin(a), f4c.FAIR_Z)
    half, mass = shared_design
    m, v, cda, ca = f4c.clump_point(mass)
    for a, b in shared_pairs(layout):
        ua, ub = layout[a], layout[b]
        clump = point("free", (ua["x"] + ub["x"])/2, (ua["y"] + ub["y"])/2, f4c.FAIR_Z - 100.0,
                      f"{m!r}  {v!r}  {cda!r}  {ca!r}")
        lines.append((fair[(a, b)], clump, float(half), f4c.SHARED_SEGS))
        lines.append((clump, fair[(b, a)], float(half), f4c.SHARED_SEGS))
    template = f4c.farm_text(single=True).splitlines()
    head = template[:template.index("---------------------- POINTS --------------------------------") + 3]
    tail = template[next(i for i, r in enumerate(template) if r.startswith("---------------------- OPTIONS")):]
    head[1] = title
    rows = head + points + ["---------------------- LINES --------------------------------------",
                            "ID      LineType   AttachA   AttachB  UnstrLen  NumSegs   Outputs",
                            "(-)       (-)        (-)       (-)       (m)       (-)      (-)",
                            *[f"{i + 1:<8d} main      {a:<9d} {b:<8d} {L!r:<12} {s_:<8d} -"
                              for i, (a, b, L, s_) in enumerate(lines)]] + tail
    return "\n".join(rows) + "\n"


def line_roles(layout):
    """For each line id (1-based, the file's order): ('anchor', unit, azimuth) or ('shared', a, b, half 'A'|'B')."""
    roles = []
    for n, u in layout.items():
        roles += [("anchor", n, az) for az, _ in u["anchors"]]
    for a, b in shared_pairs(layout):
        roles += [("shared", a, b, "A"), ("shared", a, b, "B")]
    return {i + 1: r for i, r in enumerate(roles)}


def poses(layout, shift=None):
    """Every spar at F2-S's static heave, upright, at its place; ``shift`` = (unit, dx, dy) moves one."""
    import f3b
    from openfawe.floating.platform_body import RigidPlatform
    p0, R0, _, _ = RigidPlatform.pose(np.asarray(f3b.static_state(), float))
    out = {n: (np.array([u["x"], u["y"], p0[2]]), R0) for n, u in layout.items()}
    if shift is not None:
        n, dx, dy = shift
        out[n] = (out[n][0] + np.array([dx, dy, 0.0]), R0)
    return out


def shared_fairleads(ends, layout):
    """(H, V) at every shared line's two fairleads: the A half's end A and the B half's end B."""
    roles = line_roles(layout)
    out = []
    for k, r in roles.items():
        if r[0] == "shared" and r[3] == "A":
            fa, fb = ends[k][0], ends[k + 1][1]
            out.append([(float(np.hypot(*fa[:2])), float(fa[2])), (float(np.hypot(*fb[:2])), float(fb[2]))])
    return out


def first_guess(target, spacing):
    """F4c's starting point for a chord S - 2 r_fairlead."""
    a = (float(spacing) - 2*f4c.FAIR_R)/2
    rows = f4c._line_type().split()
    diameter, mass_per_m, ea = float(rows[1]), float(rows[2]), float(rows[3])
    w = (mass_per_m - 1025.0*math.pi*diameter**2/4)*9.80665
    h, v = abs(target[0]), abs(target[1])
    half = a*1.1
    for _ in range(50):
        tan_t = (v - w*half/2)/h
        half = math.hypot(a, a*tan_t)/(1.0 + math.hypot(h, v)/ea)
    return half, max(2*v - 2*w*half, 1.0e3)/(9.80665*(1.0 - 1025.0/f4c.STEEL_KG_M3))


def design_shared(work, target, spacing=SPACING_M, log=None, tol=None):
    """(half length, clump mass) of a shared line of chord S - 2 r with fairlead (H, V) = ``target`` (magnitudes), on
    L2's two spars - F4c-M0's Newton iteration with this target and spacing."""
    tol = f4c.DESIGN_TOL/10 if tol is None else tol
    layout = units("L2", spacing)
    at_rest = poses(layout)

    def residual(half, mass):
        ends, _ = f4c.farm_at_rest(work, farm_text(layout, (half, mass)), at_rest, ic_dynamic=True)
        v = shared_fairleads(ends, layout)[0]
        h, z = float(np.mean([abs(x) for x, _ in v])), float(np.mean([abs(y) for _, y in v]))
        if log is not None:
            log.append(dict(half_m=half, mass_kg=mass, fairlead_H_V=v))
        return np.array([h/abs(target[0]) - 1.0, z/abs(target[1]) - 1.0])
    x = np.array(first_guess(target, spacing), float)
    for _ in range(15):
        r = residual(*x)
        if np.abs(r).max() <= tol:
            return float(x[0]), float(x[1])
        steps = np.array([0.05, 200.0])
        J = np.column_stack([(residual(x[0] + steps[0], x[1]) - r)/steps[0], (residual(x[0], x[1] + steps[1]) - r)/steps[1]])
        x = x - np.linalg.solve(J, r)
    raise RuntimeError(f"Newton did not reach {tol}: last residual {r}")


def anchor_pair_text(length):
    """One spar (Turbine1 at the origin) with two anchor lines of ``length`` at 90 and 270 deg (L3's middle unit's)."""
    layout = {1: dict(x=0.0, y=0.0, anchors=[(90.0, float(length)), (270.0, float(length))], shared={})}
    return layout, farm_text(layout, (1.0, 1.0), title="L3 middle unit's anchor pair (design)")


def design_mid_anchor(work, target_v, log=None, tol=None):
    """L3's middle anchor line length with the fairlead's vertical force = ``target_v`` (magnitude), by the secant
    method from OC3's length and 1.1 times it."""
    tol = f4c.DESIGN_TOL/10 if tol is None else tol

    def v_of(length):
        layout, text = anchor_pair_text(length)
        ends, _ = f4c.farm_at_rest(work, text, poses(layout), ic_dynamic=True)
        v = float(np.mean([abs(ends[k][1][2]) for k in ends]))
        if log is not None:
            log.append(dict(length_m=length, fairlead_V=v))
        return v/abs(target_v) - 1.0
    x0, x1 = f4c.LINE_L, f4c.LINE_L*1.1
    r0, r1 = v_of(x0), v_of(x1)
    for _ in range(20):
        if abs(r1) <= tol:
            return float(x1)
        x0, x1, r0 = x1, x1 - r1*(x1 - x0)/(r1 - r0), r1
        r1 = v_of(x1)
    raise RuntimeError(f"secant did not reach {tol}: last residual {r1}")


def build(name, designs, spacing=SPACING_M, rotation_rad=0.0):
    """(layout, farm text) of a layout from ``designs`` (``design``'s output)."""
    if name == "L4":
        layout = units("L4", spacing)
        return layout, farm_text(layout, designs["shared_H_V2"], rotation_rad=rotation_rad)
    layout = units(name, spacing, mid_anchor_m=designs.get("mid_anchor_m"))
    return layout, farm_text(layout, designs["shared_H_V"], rotation_rad=rotation_rad)


def unit_offsets(layout, rotation_rad):
    """Each unit's place in the farm (OpenFAST axes, m) with the layout turned by ``rotation_rad`` - F4c's
    ``unit_offsets`` for any layout."""
    c, s = math.cos(rotation_rad), math.sin(rotation_rad)
    return {str(n): [c*u["x"] - s*u["y"], s*u["x"] + c*u["y"], 0.0] for n, u in layout.items()}


def y1(out, designs, spacing=SPACING_M):
    """Y-1: each layout at rest - the shared fairleads against their design target (<= 0.1 %), and every spar's mooring
    force against one OC3 spar's, as an offset at rest (horizontal by the spar's own horizontal stiffness from two
    shifted relaxations, heave by the waterplane) <= 0.5 m."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tick = time.time()
    single_layout = {1: dict(x=0.0, y=0.0, anchors=[(0.0, f4c.LINE_L), (120.0, f4c.LINE_L), (240.0, f4c.LINE_L)],
                             shared={})}
    _, single_loads = f4c.farm_at_rest(out/"single", farm_text(single_layout, (1.0, 1.0)), poses(single_layout))
    f_single = np.asarray(single_loads[1][0], float)
    rho_g_a = 1025.0*9.80665*np.pi*(f4c.WATERPLANE_D_M/2)**2
    report = dict(what="OF-0011 rev 7 add 16, Y-1: the IMAM layouts at rest", spacing_m=spacing, designs=designs,
                  single_force_N=f_single.tolist(), layouts={})
    for name in LAYOUTS:
        layout, text = build(name, designs, spacing)
        target = designs["target_H_V2"] if name == "L4" else designs["target_H_V"]
        ends, loads = f4c.farm_at_rest(out/name, text, poses(layout))
        shared = shared_fairleads(ends, layout)
        rel = max(max(abs(abs(h)/abs(target[0]) - 1.0), abs(abs(v)/abs(target[1]) - 1.0)) for pair in shared for h, v in pair)
        offsets = {}
        for n in layout:
            f0 = np.asarray(loads[n][0], float)
            k_h = np.zeros((2, 2))
            for j, (dx, dy) in enumerate(((1.0, 0.0), (0.0, 1.0))):
                _, moved = f4c.farm_at_rest(out/f"{name}-stiff-{n}-{j}", text, poses(layout, shift=(n, dx, dy)))
                k_h[:, j] = -(np.asarray(moved[n][0], float)[:2] - f0[:2])
            d = f0 - f_single
            offsets[n] = dict(mooring_force_N=f0.tolist(), difference_N=d.tolist(), horizontal_stiffness_N_m=k_h.tolist(),
                              offset_m=[*np.linalg.solve(k_h, d[:2]).tolist(), float(d[2]/rho_g_a)])
        report["layouts"][name] = dict(
            units=len(layout), shared_lines=len(shared_pairs(layout)), shared_fairlead_H_V=shared, shared_rel=rel,
            design_passed=bool(rel <= f4c.DESIGN_TOL), offsets=offsets,
            offsets_passed=bool(all(np.abs(o["offset_m"]).max() <= f4c.OFFSET_BOUND_M for o in offsets.values())),
            farm_file=text)
        report["layouts"][name]["passed"] = report["layouts"][name]["design_passed"] and report["layouts"][name]["offsets_passed"]
    report["passed"] = all(v["passed"] for v in report["layouts"].values())
    report["wall_s"] = time.time() - tick
    (out/"imam-y1.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    return report


def design(out, spacing=SPACING_M):
    """The three designs: the shared line for one OC3 line's (H, V) and for (H, V/2), and L3's middle anchor line for
    V/2 - targets from F4c-M0's relaxed single spar."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tick = time.time()
    if M0_TARGET is None:
        raise FileNotFoundError(f4c.M0_RECEIPT)
    h, v = abs(M0_TARGET[0]), abs(M0_TARGET[1])
    logs = dict(shared_H_V=[], shared_H_V2=[], mid_anchor=[])
    designs = dict(target_H_V=[h, v], target_H_V2=[h, v/2], spacing_m=spacing)
    designs["shared_H_V"] = list(design_shared(out/"d-hv", (h, v), spacing, log=logs["shared_H_V"]))
    designs["shared_H_V2"] = list(design_shared(out/"d-hv2", (h, v/2), spacing, log=logs["shared_H_V2"]))
    designs["mid_anchor_m"] = design_mid_anchor(out/"d-mid", v/2, log=logs["mid_anchor"])
    designs.update(iterations={k: len(x) for k, x in logs.items()}, wall_s=time.time() - tick)
    (out/"designs.json").write_text(json.dumps(designs, indent=1) + "\n", encoding="utf-8")
    (out/"design-trials.json").write_text(json.dumps(logs, indent=1, default=float) + "\n", encoding="utf-8")
    return designs


if __name__ == "__main__":
    command, folder = sys.argv[1], sys.argv[2]
    spacing = float(sys.argv[sys.argv.index("--spacing") + 1]) if "--spacing" in sys.argv else SPACING_M
    if command == "design":
        print(json.dumps(design(folder, spacing), indent=1))
    elif command == "y1":
        designs = json.loads((Path(folder)/"designs.json").read_text(encoding="utf-8"))
        result = y1(folder, designs, spacing)
        print(json.dumps({k: dict(shared_rel=v["shared_rel"], passed=v["passed"],
                                  offsets={n: np.round(o["offset_m"], 4).tolist() for n, o in v["offsets"].items()})
                          for k, v in result["layouts"].items()}, indent=1, default=float))
    else:
        raise SystemExit(__doc__)
