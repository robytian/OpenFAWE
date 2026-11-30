"""Meshes of our M600 model for figures (body axes of OpenFAWE: x aft, y span, z up), from the repository case files.

Lifting surfaces: cases/qualification/m600_makani_xfoil_polars_pylons.json (81 panels); rotors: cases/rotors/
m600_rotors_makani.json; fuselage (drawn only): docs/tasks/OF-0006-body20260930/mesh/fuselage-s030-r16.npz (b1d96f3).
"""
import json
import sys

import numpy as np
import pyvista as pv

SP = str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/"
sys.path.insert(0, SP + "../../src")
from openfawe.aero.aircraft import load_aircraft  # noqa: E402

CASE = SP + "../../cases/qualification/m600_makani_xfoil_polars_pylons.json"
ROT = SP + "../../cases/rotors/m600_rotors_makani.json"
FUS = SP + "data/geo/fuselage-s030-r16.npz"


def parts():
    """Return dict of pyvista meshes in body axes: 'surfaces', 'fuselage', 'discs'."""
    a = load_aircraft(CASE)
    quads, pts = [], []
    off = 0
    for w in a.wing.wings:
        le, te = np.asarray(w.leading_edge), np.asarray(w.trailing_edge)
        for j in range(len(le) - 1):
            pts.extend([le[j], le[j + 1], te[j + 1], te[j]])
            quads.append([4, off, off + 1, off + 2, off + 3])
            off += 4
    surf = pv.PolyData(np.asarray(pts, float), faces=np.asarray(quads).ravel())
    with np.load(FUS) as d:
        nodes, fq = d["nodes"], d["quads"]
    fus = pv.PolyData(np.asarray(nodes, float), faces=np.column_stack([np.full(len(fq), 4), fq]).ravel())
    rot = json.load(open(ROT))
    discs = None
    for r in rot["rotors"]:
        disc = pv.Disc(center=r["centre_m"], inner=0.0, outer=rot["diameter_m"] / 2, normal=r["axis"], r_res=1,
                       c_res=40)
        discs = disc if discs is None else discs.merge(disc)
    return dict(surfaces=surf, fuselage=fus, discs=discs)


def placed(mesh, R, x, scale=1.0):
    """Body-axis mesh rotated by R (body to world), scaled about the body origin and moved to x."""
    m = mesh.copy()
    m.points = (scale * np.asarray(m.points)) @ np.asarray(R).T + np.asarray(x)
    return m


def attitude(p, v, alpha_deg, anchor, wind):
    """Body-to-plot rotation built from a recorded point of a flight (illustration of the attitude).

    u = velocity through the air, (v - wind)/|v - wind|; the plane of symmetry is taken through u and the tether chord
    n0 = (p - anchor)/|p - anchor| (roll approximated); the nose is pitched up from u by the recorded angle of attack.
    Returns R with columns x_b (aft), y_b (span), z_b (top) in plot axes.
    """
    u = np.asarray(v, float) - np.asarray(wind, float)
    u /= np.linalg.norm(u)
    n0 = np.asarray(p, float) - np.asarray(anchor, float)
    n0 /= np.linalg.norm(n0)
    e3 = n0 - np.dot(n0, u) * u
    e3 /= np.linalg.norm(e3)
    a = np.radians(alpha_deg)
    fwd = np.cos(a) * u + np.sin(a) * e3
    top = -np.sin(a) * u + np.cos(a) * e3
    x = -fwd
    y = np.cross(top, x)
    return np.column_stack([x, y, top])
