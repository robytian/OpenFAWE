"""3D render for Fig. 11: paths of the table-based flight (E4) and of the vortex-method flight (B'-6) over a whole
flight, with our M600 model (5 times enlarged) at one crosswind instant of the vortex-method flight, the tether chord,
the ground station and the wind arrow.

Data: data/s8-bp6/s8-trajectory3d-{E4,Bprime}.csv (repository results/s8-e4-vs-bp6-7b8b473c, OF-0010 revision 24
addendum 4); the drawn attitude is the recorded one, R_wb of data/attitude/bp7-attitude.csv at the same time (body x aft,
y span, z up to plot axes X = x_g, Y = -y_g, Z = height).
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
OUT = ROOT / "out"
SCALE = 5.0
T_KITE = float(sys.argv[1]) if len(sys.argv) > 1 else 604.0
GREY = "#8f8d86"


def load(name):
    rows = list(csv.DictReader(open(ROOT / f"data/s8-bp6/s8-trajectory3d-{name}.csv")))
    f = lambda k: np.array([float(r[k]) for r in rows])
    return f("t_s"), np.column_stack([f("x_g_m"), -f("y_g_m"), f("height_m")]), [r["mode"] for r in rows]


def attitude_at(t0):
    rows = list(csv.DictReader(open(ROOT / "data/attitude/bp7-attitude.csv", encoding="utf-8")))
    t = np.array([float(r["t_s"]) for r in rows])
    r = rows[int(np.argmin(np.abs(t - t0)))]
    R = np.array([[float(r[f"R_wb_{i}{j}"]) for j in (1, 2, 3)] for i in (1, 2, 3)])
    X = np.array([float(r["x_g_m"]), -float(r["y_g_m"]), float(r["height_m"])])
    return float(r["t_s"]), R, X


def main():
    tT, PT, mT = load("E4")
    tV, PV, mV = load("Bprime")
    pm = m600mesh.parts()
    psi = np.radians(40.0)
    wind = 10.0 * np.array([-np.cos(psi), np.sin(psi), 0.0])
    window = (1600, 1150)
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
    p.add_mesh(pv.lines_from_points(PT).tube(radius=1.3, n_sides=10), color=GREY, smooth_shading=True, ambient=0.5,
               diffuse=0.5)
    p.add_mesh(pv.lines_from_points(PV).tube(radius=0.7, n_sides=10), color=fs.C["blue"], smooth_shading=True,
               ambient=0.45, diffuse=0.6)
    p.add_mesh(pv.Cube(center=(0, 0, 3.0), x_length=18, y_length=12, z_length=6), color="#6c7684")
    p.add_mesh(pv.Cylinder(center=(0, 0, 8.0), direction=(1, 0, 0), radius=3.5, height=8, resolution=40),
               color="#3f4651", smooth_shading=True)
    anchor = np.array([0.0, 0.0, 8.0])
    t_k, R, X = attitude_at(T_KITE)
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
    img = np.asarray(p.screenshot(return_img=True))[..., :3]
    p.close()
    mask = np.any(img < 245, axis=2)
    rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    box = (max(cols[0] - 20, 0), max(rows[0] - 20, 0), min(cols[-1] + 20, img.shape[1]), min(rows[-1] + 20, img.shape[0]))
    OUT.mkdir(exist_ok=True)
    Image.fromarray(img).crop(box).save(OUT / "render_trajectories.png")
    (OUT / "render_trajectories.json").write_text(json.dumps(dict(
        box=[int(b) for b in box], wind_label=[float(wx) - box[0], float(window[1] - wy) - box[1]], t_kite=t_k,
        note="recorded attitude R_wb of the vortex-method flight"), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
