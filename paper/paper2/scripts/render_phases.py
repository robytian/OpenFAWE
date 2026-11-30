"""Six renders of one TurnKey flight for Fig. 4: in each panel the path
flown before the phase is grey, the path of the phase is coloured, and our M600 model (3.5 times enlarged) is drawn at
one instant of the phase with the tether chord to the ground station; same camera in all panels; few arrows.

Trajectory: data/s8/s8-trajectory3d-E4.csv (the table-based flight; hover every 0.2 s, flight modes every 0.1 s).
The drawn kite takes the RECORDED attitude and position of the same flight at the nearest time:
data/attitude/s0b-e4-attitude.csv (R_wb, body x aft, y span, z up to plot axes X = x_g, Y = -y_g, Z = height;
2026-11-07, OF-0010 revision 24 addendum 4).
"""
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
import m600mesh  # noqa: E402

pv.OFF_SCREEN = True
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/res/turnkey-time-history-on.csv.gz"
OUT = ROOT / "out"
SCALE = 3.5
GREY = "#b9b7b0"
GROUPS = [  # (modes, instant of the drawn kite in s)
    (["PilotHover", "Perched", "HoverAscend", "HoverPayOut", "HoverPrepTransformGsUp", "HoverTransformGsUp",
      "HoverFullLength"], 300.0),
    (["HoverAccel", "TransIn"], 393.0),
    (["CrosswindNormal"], 609.0),
    (["CrosswindPrepTransOut", "HoverTransOut"], 890.0),
    (["HoverPrepTransformGsDown", "HoverTransformGsDown", "HoverReelIn"], 1150.0),
    (["HoverDescend"], 1425.0),
]


def recorded():
    rows = list(csv.DictReader(open(ROOT / "data/attitude/s0b-e4-attitude.csv", encoding="utf-8")))
    t = np.array([float(r["t_s"]) for r in rows])
    R = np.array([[[float(r[f"R_wb_{i}{j}"]) for j in (1, 2, 3)] for i in (1, 2, 3)] for r in rows])
    X = np.array([[float(r["x_g_m"]), -float(r["y_g_m"]), float(r["height_m"])] for r in rows])
    return t, R, X


REC = None


def load():
    """Path and modes of the table-based flight (S0b export, data/s8/s8-trajectory3d-E4.csv); the angle of attack used
    only to draw the attitude is taken at the nearest time from the same flight without the power system (DATA)."""
    rows = list(csv.DictReader(open(ROOT / "data/s8/s8-trajectory3d-E4.csv")))
    f = lambda k: np.array([float(r[k]) for r in rows])
    t = f("t_s")
    P = np.column_stack([f("x_g_m"), -f("y_g_m"), f("height_m")])
    r0 = list(csv.DictReader(gzip.open(DATA, "rt")))
    t0 = np.array([float(r["t_s"]) for r in r0])
    a0 = np.array([float(r["alpha_deg"]) for r in r0])
    alpha = a0[np.clip(np.searchsorted(t0, t), 0, len(t0) - 1)]
    return t, P, [r["mode"] for r in rows], alpha


def scene(t, P, modes, alpha, pm, group, t_kite, wind, window=(1600, 1150)):
    p = pv.Plotter(off_screen=True, window_size=list(window))
    p.set_background("white")
    p.enable_anti_aliasing("ssaa")
    lines = []
    for x in np.arange(-450, 51, 50):
        lines.append([[x, -50, 0], [x, 400, 0]])
    for y in np.arange(-50, 401, 50):
        lines.append([[-450, y, 0], [50, y, 0]])
    pts = np.array([q for l in lines for q in l], float)
    cells = np.hstack([[2, 2 * k, 2 * k + 1] for k in range(len(lines))])
    p.add_mesh(pv.PolyData(pts, lines=cells), color=fs.GRID, line_width=1.2, lighting=False)
    inside = np.array([m in group for m in modes]) if group else np.zeros(len(modes), bool)
    first = int(np.argmax(inside)) if inside.any() else len(modes)
    if first > 1:
        p.add_mesh(pv.lines_from_points(P[: first + 1]).tube(radius=0.8, n_sides=8), color=GREY, lighting=False)
    if inside.any():
        idx = np.where(inside)[0]
        # one tube per contiguous phase colour inside the group
        phase = [fs.mode_to_phase(modes[i]) for i in idx]
        s = 0
        for k in range(1, len(idx) + 1):
            if k == len(idx) or phase[k] != phase[s]:
                seg = P[idx[s]: idx[min(k, len(idx) - 1)] + 1]
                if len(seg) > 1:
                    r = 0.7 if phase[s] == "Crosswind" else 1.2
                    p.add_mesh(pv.lines_from_points(seg).tube(radius=r, n_sides=10), color=fs.PHASE_COLOR[phase[s]],
                               smooth_shading=True, ambient=0.45, diffuse=0.6)
                s = k
    p.add_mesh(pv.Cube(center=(0, 0, 3.0), x_length=18, y_length=12, z_length=6), color="#6c7684")
    p.add_mesh(pv.Cylinder(center=(0, 0, 8.0), direction=(1, 0, 0), radius=3.5, height=8, resolution=40),
               color="#3f4651", smooth_shading=True)
    anchor = np.array([0.0, 0.0, 8.0])
    if t_kite is not None:
        global REC
        if REC is None:
            REC = recorded()
        j = int(np.argmin(np.abs(REC[0] - t_kite)))
        R, X = REC[1][j], REC[2][j]
        p.add_mesh(m600mesh.placed(pm["surfaces"], R, X, SCALE), color="#c9ced6", ambient=0.5, diffuse=0.6,
                   show_edges=True, edge_color="#2f3640", line_width=0.8)
        p.add_mesh(m600mesh.placed(pm["fuselage"], R, X, SCALE), color="#b9bec6", smooth_shading=True)
        p.add_mesh(m600mesh.placed(pm["discs"], R, X, SCALE), color="#4a525e", opacity=0.75, lighting=False)
        bridle = X - SCALE * 4.786 * R[:, 2]
        p.add_mesh(pv.lines_from_points(np.array([anchor, bridle])), color="#2b2f36", line_width=2.0)
    wdir = wind / np.linalg.norm(wind)
    w0 = np.array([-40.0, 300.0, 330.0])
    p.add_mesh(pv.Arrow(start=w0, direction=wdir, scale=90, tip_length=0.22, tip_radius=0.045, shaft_radius=0.014),
               color="#2b2f36")
    focus = np.array([-195.0, 165.0, 175.0])
    d = np.array([0.40, -0.84, 0.27])
    d /= np.linalg.norm(d)
    p.camera.focal_point = focus
    p.camera.position = focus + 1250 * d
    p.camera.up = (0, 0, 1)
    p.camera.view_angle = 30.0
    p.render()
    ren = p.renderer
    ren.SetWorldPoint(*(w0 + 45 * wdir), 1.0)
    ren.WorldToDisplay()
    wx, wy, _ = ren.GetDisplayPoint()
    img = p.screenshot(return_img=True)
    p.close()
    return img, (float(wx), float(window[1] - wy))


def main():
    t, P, modes, alpha = load()
    pm = m600mesh.parts()
    psi = np.radians(40.0)
    wind = 10.0 * np.array([-np.cos(psi), np.sin(psi), 0.0])
    full, _ = scene(t, P, modes, alpha, pm, sum((g for g, _ in GROUPS), []), None, wind)
    mask = np.any(np.asarray(full)[..., :3] < 245, axis=2)
    rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    box = (max(cols[0] - 30, 0), max(rows[0] - 30, 0), min(cols[-1] + 30, mask.shape[1]),
           min(rows[-1] + 30, mask.shape[0]))
    meta = dict(box=[int(b) for b in box], panels=[])
    OUT.mkdir(exist_ok=True)
    for k, (group, tk) in enumerate(GROUPS):
        img, wpos = scene(t, P, modes, alpha, pm, group, tk, wind)
        Image.fromarray(np.asarray(img)[..., :3]).crop(box).save(OUT / f"render_phase_{k + 1}.png")
        meta["panels"].append(dict(modes=group, t_kite=tk, wind_label=[wpos[0] - box[0], wpos[1] - box[1]]))
    (OUT / "render_phases.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
