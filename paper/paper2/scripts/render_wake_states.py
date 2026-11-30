"""Off-screen renders of the five stored wake states of the vortex-method flight (B'-6), for Fig. 12.

Data: data/fig17/*.vtp, exported from the five complete wake states that B'-6 stored, one in
each vortex-method mode (OpenFAWE Studio A4 import and A2 export, script fig17_states.py, commit c62947f4; checks in
data/fig17/check-receipt.json; OF-0010 revision 19 addenda 21 and 30). Only drawn here, nothing is recomputed.
The .vtp files (87 MB) are not included in this repository.

wake_<k>.vtp      line cells of the lifting-surface wake (ring = 0) and of the rotor ring tubes (ring = 1),
                  cell data Gamma_m2_s (circulation, m^2/s)
surfaces_<k>.vtp  the 81 lifting-surface panels
fuselage_<k>.vtp  the fuselage (drawn only, not in the aerodynamic model)
Coordinates are world coordinates in metres with z up, the same frame as render_trajectories.py.
Close-up states are clipped to a cube of +-HALF_CLOSE m around the airframe, crosswind states are drawn whole.
The CrosswindNormal state is drawn twice: from the ground-station side ("wide") and from the side, normal to the mean
wind ("side"), which shows the helical wake carried downstream. The fifth stored state
(CrosswindPrepTransOut, k = 82 201, 2 s into the mode) is no longer drawn: it showed the same loops as CrosswindNormal.
Writes one PNG per state and a JSON with the crop box and the screen position of the wind arrow.
"""
import csv
import json
from pathlib import Path

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

pv.OFF_SCREEN = True
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "fig17"
OUT = ROOT / "out"

STATES = [  # (period k, mode, view)
    ("0038759", "HoverAccel", "close"),
    ("0039261", "TransIn", "close"),
    ("0091389", "HoverTransOut", "close"),
    ("0044979", "CrosswindNormal", "wide"),
    ("0044979", "CrosswindNormal", "side"),
]
HALF_CLOSE = 32.0
AGE = 18.72  # wake age kept in B'-6: 1872 rows of 0.01 s
ENLARGE = 3.0  # airframe drawn enlarged in the crosswind views
GAMMA_MAX = 20.0  # colour scale of |Gamma| (m^2/s); larger values take the darkest colour
CMAP = LinearSegmentedColormap.from_list("wake", ["#cfdcef", "#8fb2e2", "#2a78d6", "#0b2d6b"])
RING = "#e34948"
SURF = "#e9e7df"
INK = "#1d1d1b"
FUS = "#8a8f98"
PSI = np.radians(40.0)
WIND = np.array([-np.cos(PSI), np.sin(PSI), 0.0])  # direction the wind blows to, as in render_trajectories.py
SIDE = np.cross(WIND, [0.0, 0.0, 1.0])


def path(t0, t1):
    """Flight path of B'-6 from data/s8-bp6 (0.2 s), in the frame of the .vtp files: (x_g, -y_g, -z_g)."""
    rows = [r for r in csv.DictReader(open(ROOT / "data/s8-bp6/s8-trajectory3d-Bprime.csv"))
            if t0 <= float(r["t_s"]) <= t1]
    return pv.lines_from_points(np.array([[float(r["x_g_m"]), -float(r["y_g_m"]), -float(r["z_g_m"])] for r in rows]))


def enlarged(mesh, centre, factor):
    m = mesh.copy()
    m.points = centre + factor * (m.points - centre)
    return m


def load(k):
    w = pv.read(DATA / f"wake_{k}.vtp")
    s = pv.read(DATA / f"surfaces_{k}.vtp")
    f = pv.read(DATA / f"fuselage_{k}.vtp")
    return w, s, f


def render(k, mode, view):
    w, s, f = load(k)
    centre = np.asarray(f.center)
    ring = w.cell_data["ring"]
    wing = w.extract_cells(np.where(ring == 0)[0])
    rings = w.extract_cells(np.where(ring == 1)[0])
    if view == "close":
        b = [centre[0] - HALF_CLOSE, centre[0] + HALF_CLOSE, centre[1] - HALF_CLOSE, centre[1] + HALF_CLOSE,
             centre[2] - HALF_CLOSE, centre[2] + HALF_CLOSE]
        wing = wing.clip_box(b, invert=False)
        rings = rings.clip_box(b, invert=False)
    wing.cell_data["absG"] = np.abs(wing.cell_data["Gamma_m2_s"])
    wide = view in ("wide", "side")
    window = (1500, 1200) if view == "close" else (1800, 1300)
    p = pv.Plotter(off_screen=True, window_size=list(window))
    p.set_background("white")
    p.enable_anti_aliasing("ssaa")
    p.add_mesh(wing, scalars="absG", cmap=CMAP, clim=(0.0, GAMMA_MAX),
               line_width=1.2 if wide else 1.3,
               lighting=False, show_scalar_bar=False)
    p.add_mesh(rings, color=RING, opacity=0.45 if view == "close" else 0.6, line_width=0.8, lighting=False)
    if wide:
        s, f = enlarged(s, centre, ENLARGE), enlarged(f, centre, ENLARGE)
    p.add_mesh(s, color=SURF, ambient=0.5, diffuse=0.55, specular=0.0, show_edges=True, edge_color=INK,
               line_width=0.8 if view == "close" else 0.5)
    p.add_mesh(f, color=FUS, smooth_shading=True, ambient=0.4, diffuse=0.6)
    if view == "close":
        focus = centre + 6.0 * WIND - 8.0 * np.array([0, 0, 1.0])
        d = SIDE - 0.55 * WIND + 0.42 * np.array([0, 0, 1.0])
        dist, w0, wl = 78.0, centre - 16.0 * WIND + np.array([0, 0, 4.0]), 10.0
    elif view == "side":
        wb = np.asarray(wing.bounds).reshape(3, 2).mean(axis=1)
        focus = wb
        d = SIDE + 0.18 * np.array([0, 0, 1.0])
        dist, w0, wl = 740.0, wb - 150.0 * WIND + np.array([0, 0, 175.0]), 80.0
        p_traj = path(0.01 * int(k) - AGE, 0.01 * int(k))
    else:
        wb = np.asarray(wing.bounds).reshape(3, 2).mean(axis=1)
        e3 = wb / np.linalg.norm(wb)
        a = np.radians(30.0)
        focus = wb
        d = -np.cos(a) * e3 + np.sin(a) * SIDE + 0.12 * np.array([0, 0, 1.0])
        dist, w0, wl = 790.0, wb - 110.0 * WIND + 60.0 * SIDE + np.array([0, 0, 135.0]), 80.0
        p_traj = path(0.01 * int(k) - AGE, 0.01 * int(k))
    d /= np.linalg.norm(d)
    if wide:
        p.add_mesh(p_traj, color="#8f8d86", line_width=2.0, lighting=False)
    p.add_mesh(pv.Arrow(start=w0, direction=WIND, scale=wl, tip_length=0.25, tip_radius=0.05, shaft_radius=0.016),
               color=INK)
    p.camera.focal_point = focus
    p.camera.position = focus + dist * d
    p.camera.up = (0, 0, 1)
    p.camera.view_angle = 30.0
    p.renderer.ResetCameraClippingRange()
    p.render()
    ren = p.renderer
    ends = []
    for q in (w0, w0 + wl * WIND):
        ren.SetWorldPoint(*q, 1.0)
        ren.WorldToDisplay()
        ends.append(ren.GetDisplayPoint()[:2])
    assert all(0 < e[0] < window[0] and 0 < e[1] < window[1] for e in ends), (mode, ends)
    ren.SetWorldPoint(*(w0 + 0.5 * wl * WIND), 1.0)
    ren.WorldToDisplay()
    wx, wy, _ = ren.GetDisplayPoint()
    img = np.asarray(p.screenshot(return_img=True))[..., :3]
    p.close()
    mask = np.any(img < 248, axis=2)
    rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    box = (max(cols[0] - 12, 0), max(rows[0] - 12, 0), min(cols[-1] + 12, img.shape[1]),
           min(rows[-1] + 12, img.shape[0]))
    name = f"render_wake_{k}.png" if view != "side" else f"render_wake_{k}_side.png"
    Image.fromarray(img).crop(box).save(OUT / name)
    return dict(k=int(k), mode=mode, view=view, file=name, box=[int(x) for x in box],
                wind_label=[float(wx) - box[0], float(window[1] - wy) - box[1]],
                n_wing_lines=int(wing.n_cells), n_ring_lines=int(rings.n_cells),
                gamma_abs_max=float(np.max(wing.cell_data["absG"])))


def main():
    OUT.mkdir(exist_ok=True)
    meta = [render(*st) for st in STATES]
    (OUT / "render_wake_states.json").write_text(json.dumps(dict(
        states=meta, gamma_max=GAMMA_MAX, half_close_m=HALF_CLOSE, wind_psi_deg=40.0,
        source="data/fig17 (OF-0010 revision 19 addenda 21, 30)"), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
